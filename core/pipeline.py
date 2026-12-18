"""Drawing -> recipe -> solid -> STEP (+ report), usable from the GUI and the command line.

    python -m core.pipeline drawing.pdf -o part.step [--compare reference.step] [--stl part.stl]

Family A (revolved) parts: a dimensioned section view is used when the drawing has one;
an isometric wireframe without dimensions is the fallback (needs a scale reference).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from core.models.recipe import PartFamily, PartRecipe

log = logging.getLogger(__name__)


@dataclass
class ConversionResult:
    recipe: PartRecipe
    solid: object  # cq.Solid
    step_path: Path | None = None
    timings: dict[str, float] = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    dimension_use: list[dict] = field(default_factory=list)
    comparison: dict | None = None
    preview_png: Path | None = None
    section: object = None  # SectionResult the model was built from (for verification)
    verification: dict | None = None  # strict check of the model against its drawing

    def report(self) -> dict:
        from core.validate.drawing_check import public

        part = self.recipe.revolved
        return {
            "source": self.recipe.source_drawing,
            "family": self.recipe.family.value,
            "material": self.recipe.material,
            "step": str(self.step_path) if self.step_path else None,
            "timings_s": {k: round(v, 3) for k, v in self.timings.items()},
            "checks": self.checks,
            "dimensions": self.dimension_use,
            "notes_for_review": part.notes if part else [],
            "derivation": part.info if part else [],
            "profile": [s.model_dump() for s in part.segments] if part else [],
            "comparison": self.comparison,
            "verification": public(self.verification),
        }


def convert(
    drawing_path: str | Path,
    step_path: str | Path | None = None,
    reference_step: str | Path | None = None,
    progress=lambda p: None,
    cancelled=lambda: False,
) -> ConversionResult:
    from core.analysis.section_profile import SectionError, section_to_part
    from core.builders.revolved import build_revolved
    from core.export.step import export_step
    from core.importers import load_drawing
    from core.validate.remeasure import mass_kg, measure_faces

    t = {}
    t0 = time.perf_counter()
    doc = load_drawing(drawing_path)
    t["import"] = time.perf_counter() - t0
    progress(25)
    if cancelled():
        raise RuntimeError("Cancelled")
    tb = doc.title_block
    sheet_scale = tb.sheet_scale[0] / tb.sheet_scale[1] if tb and tb.sheet_scale else 1.0
    page = doc.pages[0]

    t1 = time.perf_counter()
    dim_use: list[dict] = []
    try:
        sec = section_to_part(page, sheet_scale)
        part = sec.part
        for k, d in enumerate(sec.dims):
            pd = d.parsed
            dim_use.append(
                {
                    "text": d.raw,
                    "kind": pd.kind.value,
                    "build_value": pd.value,
                    "limits": [pd.lower, pd.upper] if pd.upper is not None else None,
                    "reference": pd.is_reference,
                    "basic": pd.is_basic,
                    "limit": pd.limit_kind,
                    "used_for": sec.used.get(k, "not used"),
                }
            )
    except SectionError as exc:
        if "scanned" in str(exc):
            raise RuntimeError(str(exc)) from exc
        raise RuntimeError(
            f"{exc} Drawings without a dimensioned section view need the wireframe path, "
            "which asks for a scale reference (overall Ø or length) in the GUI."
        ) from exc
    t["recipe"] = time.perf_counter() - t1
    progress(50)

    recipe = PartRecipe(
        family=PartFamily.REVOLVED,
        source_drawing=str(drawing_path),
        title_block=tb,
        revolved=part,
        material=tb.material if tb else None,
    )
    t2 = time.perf_counter()
    solid = build_revolved(part)
    t["build"] = time.perf_counter() - t2
    progress(65)

    checks: dict = {"valid": bool(solid.isValid()), "volume_mm3": round(solid.Volume(), 4)}
    m = mass_kg(solid, recipe.material or "")
    if m is not None:
        checks["mass_kg"] = round(m, 4)
        if tb and tb.mass_kg:
            checks["title_block_mass_kg"] = tb.mass_kg
            checks["mass_diff_pct"] = round(100 * (m - tb.mass_kg) / tb.mass_kg, 2)
            checks["mass_ok_5pct"] = abs(m - tb.mass_kg) <= 0.05 * tb.mass_kg
    faces = measure_faces(solid)
    checks["faces"] = {k: sum(1 for f in faces if f.kind == k) for k in sorted({f.kind for f in faces})}
    checks["diameters"] = sorted({round(2 * f.radius, 4) for f in faces if f.kind == "cylinder"})
    checks["fillet_radii"] = sorted({round(f.radius, 4) for f in faces if f.kind == "torus"})

    res = ConversionResult(recipe=recipe, solid=solid, timings=t, checks=checks, dimension_use=dim_use, section=sec)
    if step_path:
        t3 = time.perf_counter()
        name = (
            " ".join(x for x in ((tb.drawing_number if tb else None), (tb.title if tb else None)) if x) or Path(drawing_path).stem
        )
        res.step_path = export_step(solid, step_path, name)
        t["export"] = time.perf_counter() - t3
    progress(75)
    if cancelled():
        raise RuntimeError("Cancelled")

    from core.validate.drawing_check import verify

    t5 = time.perf_counter()
    try:
        res.verification = verify(res, page)
    except Exception as exc:  # noqa: BLE001 - the model stands, but say clearly that it was not checked
        log.exception("Check against the drawing failed")
        res.verification = {"verdict": "NOT CHECKED", "reason": f"The check stopped with an error: {exc}"}
    t["verify"] = time.perf_counter() - t5
    progress(90)

    if reference_step:
        from core.validate.compare_step import compare, load_step

        t4 = time.perf_counter()
        c = compare(solid, load_step(reference_step))
        t["compare"] = time.perf_counter() - t4
        res.comparison = {
            "reference": str(reference_step),
            "volume_generated": round(c.volume_generated, 4),
            "volume_reference": round(c.volume_reference, 4),
            "volume_diff_pct": c.volume_diff_pct,
            "max_deviation_mm": c.max_deviation,
            "mean_deviation_mm": c.mean_deviation,
            "p95_deviation_mm": c.p95_deviation,
            "bbox_generated": c.bbox_generated,
            "bbox_reference": c.bbox_reference,
            "pass": abs(c.volume_diff_pct) < 1.0 and c.max_deviation < 0.1,
        }
    t["total"] = time.perf_counter() - t0
    progress(100)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="drawto3d", description="Convert a 2D drawing into a STEP model.")
    ap.add_argument("drawing")
    ap.add_argument("-o", "--output", help="STEP file to write (default: next to the drawing)")
    ap.add_argument("--compare", help="reference STEP to compare against")
    ap.add_argument("--stl", help="also write an STL mesh")
    ap.add_argument("--png", help="also write a cut-away picture of the model")
    ap.add_argument("--report", help="JSON report path (default: <output>.report.json)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    out = Path(a.output) if a.output else Path(a.drawing).with_suffix(".step")
    res = convert(a.drawing, out, a.compare)
    if a.stl:
        from core.export.step import export_mesh

        export_mesh(res.solid, a.stl)
    if a.png:
        from core.export.preview import render_png

        render_png(res.solid, a.png, title=Path(a.drawing).stem)
    rep = Path(a.report) if a.report else out.with_suffix(".report.json")
    rep.write_text(json.dumps(res.report(), indent=2, default=str), encoding="utf-8")
    print(f"STEP:   {res.step_path}")
    print(f"Report: {rep}")
    print(f"Checks: {json.dumps(res.checks, default=str)}")
    from core.validate.drawing_check import VERDICT_TEXT, reasons

    print(f"Check:  {VERDICT_TEXT[res.verification['verdict']]}")
    for r in reasons(res.verification):
        print(f"  {r}")
    if res.comparison:
        c = res.comparison
        print(
            f"Compare: volume diff {c['volume_diff_pct']:.2e}%  max dev {c['max_deviation_mm']:.2e} mm  "
            f"-> {'PASS' if c['pass'] else 'FAIL'}"
        )
    for n in res.recipe.revolved.info:
        print(f"  info:   {n}")
    for n in res.recipe.revolved.notes:
        print(f"  review: {n}")
    print(f"Time:   {res.timings['total']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
