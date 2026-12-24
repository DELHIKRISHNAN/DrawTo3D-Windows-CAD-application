"""Conversion of plates, blocks and discs from their plan, front and side views (no section view on the sheet)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from core.models.recipe import PartFamily, PartRecipe

log = logging.getLogger(__name__)
LEAST = 0.93  # share of the edges that must agree, both ways, before a model is offered
MAX_SIDE = 5200  # px: a larger scan is read at half its size


def plate_of(doc):
    """The plate that the three views of this sheet show (core.analysis.plate.Plate), or None.  Kept on the page."""
    if not doc.pages:
        return None
    page = doc.pages[0]
    if page._plate is None:
        page._plate = [_look(doc, page)]
    return page._plate[0]


def _look(doc, page):
    from core.analysis.plate import read_plate

    t = time.perf_counter()
    try:
        gray, numbers = _picture(doc, page)
        p = read_plate(gray, numbers) if gray is not None else None
        if p is not None and min(p.explained, p.present) < LEAST:
            log.debug("The three views do not agree with one plate: %.2f, %.2f", p.explained, p.present)
            p = None
        if p is not None:
            from core.builders.layers import build_layers, volume_of

            solid = build_layers(p)
            if abs(solid.Volume() / volume_of(p) - 1) > 0.01:
                raise ValueError("the solid does not have the volume of its sections")
            p.body, p.also = solid, _second_reading(page)
    except Exception as exc:  # noqa: BLE001 - one reader of several: the others still get their turn
        log.debug("Not a plate: %s", exc)
        p = None
    log.debug("Looked for a plate: %.1f s", time.perf_counter() - t)
    return p


def _second_reading(page) -> list[float]:
    """Numbers among the texts of the page, without the marks of its grid along the rim"""
    from core.analysis.plate import numbers_in

    w, h = page.width_mm, page.height_mm
    inside = [t for t in page.texts if 0.06 * w < t.cx < 0.94 * w and 0.06 * h < t.cy < 0.94 * h]
    return numbers_in([x for t in inside for x in t.text.split()])


def _picture(doc, page) -> tuple[np.ndarray | None, list[float] | None]:
    """The sheet as a picture, and its numbers when the file has them as text"""
    if page._grey is not None:
        gray = _own_size(doc, page._grey[0])
        if max(gray.shape) > MAX_SIDE:
            from PIL import Image

            gray = np.asarray(Image.fromarray(gray).reduce(2))
        return gray, None
    if Path(doc.source_path).suffix.lower() != ".pdf":
        return None, None
    import pymupdf

    from core.analysis.plate import numbers_in

    with pymupdf.open(doc.source_path) as f:
        sheet = f[page.index]
        dpi = min(200, 4800 / max(sheet.rect.width, sheet.rect.height) * 72)
        pix = sheet.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
    return gray, numbers_in([w for t in page.texts for w in t.text.split()])


def _own_size(doc, gray: np.ndarray) -> np.ndarray:
    """A coarse picture is enlarged for reading its text; its lines are cleaner as they were"""
    from PIL import Image

    if Path(doc.source_path).suffix.lower() == ".pdf":
        return gray
    with Image.open(doc.source_path) as im:
        f = max(im.size) / max(gray.shape)
    if f > 0.95:
        return gray
    im = Image.fromarray(gray)
    return np.asarray(im.resize((round(im.width * f), round(im.height * f)), Image.BOX))


def convert_plate(doc, p, step_path=None, look=None, progress=lambda q: None):
    """ConversionResult of a plate; it says plainly what was printed, what was measured and what does not fit."""
    from core.pipeline import ConversionResult
    from core.validate.drawing_check import stated_mass_kg
    from core.validate.remeasure import mass_kg, measure_faces

    tb, solid = doc.title_block, p.body
    unit = {"diameter": "Ø", "radius": "R", "linear": ""}
    text = lambda s: f"{unit[s.kind]}{s.value:g}"  # noqa: E731
    measured = sorted({(s.what, s.kind, s.value) for s in p.sizes if not s.printed and s.value})
    printed = sorted({(s.kind, s.value) for s in p.sizes if s.printed and s.value})
    agree = f"{100 * p.explained:.0f}% of the visible edges in the front and side view are in the model, and " + (
        f"{100 * p.present:.0f}% of the edges of the model are drawn there."
    )
    rows = []
    if measured:
        by: dict[str, list[str]] = {}
        for what, kind, v in measured:
            by.setdefault(what, []).append(f"{unit[kind]}{v:g}")
        listed = "; ".join(f"{w} {', '.join(v)}" for w, v in by.items())
        rows.append(f"Measured, because no printed number was found for them: {listed}. Compare them with the sheet.")
    if p.unmatched:
        rows.append("Read on the sheet, but no size of the model: " + ", ".join(f"{v:g}" for v in p.unmatched) + ".")
    if p.unused:
        rows.append("Drawn in the plan view, but not in the model: circle " + ", ".join(p.unused) + ".")
    if any(p.solid):
        rows.append("Some bodies are drawn running into the part. They were joined with it, not cut out of it.")
    first = f"The app built the part from its plan, front and side views. {agree}"
    dims = [
        {
            "text": text(s),
            "kind": s.kind,
            "build_value": s.value,
            "suggested_value": s.value,
            "confirmed_by_user": False,
            "adjusted_to_add_up": False,
            "limits": None,
            "reference": False,
            "basic": False,
            "limit": None,
            "used_for": s.what,
        }
        for s in {(s.kind, s.value): s for s in p.sizes if s.printed}.values()
    ]
    recipe = PartRecipe(
        family=PartFamily.PRISMATIC,
        source_drawing=doc.source_path,
        title_block=tb,
        material=tb.material if tb else None,
        body={
            "notes": [first, *rows],
            "info": ["Sizes as printed: " + ", ".join(f"{unit[k]}{v:g}" for k, v in printed)] if printed else [],
            "layers": [
                {
                    "from": round(y.z0, 4),
                    "to": round(y.z1, 4),
                    "outlines": [_outline(p, n, w) for w in y.walls],
                }
                for n, y in enumerate(p.layers)
            ],
        },
    )
    faces = measure_faces(solid)
    checks = {
        "valid": bool(solid.isValid()),
        "volume_mm3": round(solid.Volume(), 4),
        "faces": {k: sum(1 for f in faces if f.kind == k) for k in sorted({f.kind for f in faces})},
        "diameters": sorted({round(2 * f.radius, 4) for f in faces if f.kind == "cylinder"}),
        "fillet_radii": sorted({round(f.radius, 4) for f in faces if f.kind == "torus"}),
        "edges_explained": round(p.explained, 4),
        "edges_drawn": round(p.present, 4),
    }
    m, stated = mass_kg(solid, recipe.material or ""), stated_mass_kg(doc.pages[0])
    weight = ""
    if m is not None:
        checks["mass_kg"] = round(m, 4)
    if stated:
        kg = m if m is not None else solid.Volume() * 7.85e-6
        weight = f" Weight: model {kg:.4g} kg{'' if m is not None else ' if it is steel'}, drawing {stated:g} kg."
    res = ConversionResult(recipe=recipe, solid=solid, checks=checks, dimension_use=dims)
    name = " ".join(x for x in ((tb.drawing_number if tb else None), (tb.title if tb else None)) if x)
    res.product_name = name or Path(doc.source_path).stem
    res.suggested = True
    try:
        from core.validate.plain_check import verify_plate

        res.verification = verify_plate(p)
        res.verification["weight"] = weight
        recipe.body["notes"] = [r for r in rows if r.startswith(("Some bodies", "Drawn in"))]
    except Exception as exc:  # noqa: BLE001 - the model is there; that it could not be checked is said
        log.debug("The check stopped", exc_info=True)
        res.verification = {"verdict": "NOT CHECKED", "reason": f"{first}{weight} The check stopped with an error: {exc}"}
    if step_path:
        res.save_step(step_path, look)
    progress(100)
    return res


def _outline(p, n: int, w) -> dict:
    from core.analysis.layers import area_of

    def one(q) -> dict:
        if q.kind == "circle":
            return {"circle": round(2 * q.radius, 4), "at": [round(float(c), 4) for c in q.center]}
        return {q.kind: [[round(float(c), 4) for c in xy] for xy in (q.points if len(q.points) else area_of(q).exterior.coords)]}

    out = one(p.loops[w.low])
    if w.low != w.high:
        out |= {"to": one(p.loops[w.high]), "edge": w.shape}
        if w.size:
            out["radius"] = w.size
    if w.low in p.solid[n]:
        out["joined"] = True
    return out
