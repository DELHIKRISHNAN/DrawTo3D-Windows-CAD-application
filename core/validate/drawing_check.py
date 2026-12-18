"""Strict verification of a converted model against its own drawing (no reference CAD needed).

Checks, each reported separately:

1. Solid:     one valid, closed solid.
2. Profile:   the model is sliced through its axis and the cut outline is compared point by
              point with the section outline drawn on the sheet (both directions).  The only
              allowed differences are those the dimensions demand (mid-tolerance building,
              radius/chamfer callouts that differ from the drawn size).
3. Dimensions: every dimension on the drawing is re-measured on the model: Ø on cylinders,
              lengths between planes, radii on fillets, chamfer legs, angles on cones.
              PASS = the dimension was tied to a feature and a feature of that kind measures inside
              the limits; FAIL = it was tied to one but none does; UNVERIFIED = the converter
              tied it to nothing (inspection-only dimensions such as gauge balls end here).
4. Mass:      model mass (material density) against a mass/weight stated on the drawing.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from core.models.dimension import DimKind

PROFILE_TOL_MM = 0.10  # spec acceptance: max deviation 0.1 mm
MASS_TOL_PCT = 3.0

VERDICT_TEXT = {
    "PASS": "PASSED: the model matches the drawing",
    "PASS WITH CHECKS": "PASSED, please check the points below",
    "FAIL": "FAILED: the model does not match the drawing",
    "NOT CHECKED": "NOT CHECKED: the check could not run",
}
STATUS_TEXT = {"PASS": "OK", "CHECK": "Check", "FAIL": "Wrong", "UNVERIFIED": "Not checked"}


def reasons(v: dict) -> list[str]:
    """The result in plain sentences (dialog, Check tab, log, command line)."""
    if v["verdict"] == "NOT CHECKED":
        return [v.get("reason", "Unknown reason.")]
    out = []
    if v["solid"]["status"] == "FAIL":
        out.append(f"The model is not one valid solid ({v['solid']['solids']} solids).")
    p = v["profile"]
    if p["status"] == "UNVERIFIED":
        out.append("Outline: not compared.")
    else:
        why = {
            "PASS": "",
            "CHECK": "; the dimensions and notes on the drawing ask for this difference",
            "FAIL": "; nothing on the drawing explains this",
        }[p["status"]]
        out.append(f"Outline: largest difference from the drawn section {p['max_mm']:.3f} mm{why}.")
    n = v["dimension_summary"]
    text = f"Dimensions: {n['PASS']} measured inside their limits, {n['FAIL']} outside"
    if n["UNVERIFIED"]:
        text += f", {n['UNVERIFIED']} not checked (not tied to a feature of the model)"
    out.append(text + ".")
    m = v["mass"]
    if m["drawing_kg"] is None:
        out.append("Weight: none stated on the drawing.")
    elif m["model_kg"] is None:
        out.append(f"Weight: the drawing says {m['drawing_kg']:g} kg, but the material is unknown.")
    else:
        tail = "" if m["status"] == "PASS" else "; check the material and the stated weight"
        out.append(f"Weight: model {m['model_kg']:.3f} kg, drawing {m['drawing_kg']:g} kg ({m['diff_pct']:+.1f}%){tail}.")
    return out


def public(v: dict | None) -> dict | None:
    """The result without plot arrays and with open limits as None: safe to write as JSON."""

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(y) for k, y in x.items() if not str(k).startswith("_")}
        if isinstance(x, list):
            return [clean(y) for y in x]
        return None if isinstance(x, float) and not math.isfinite(x) else x

    return clean(v) if v else None


# ----------------------------------------------------------------------------- slicing
def model_section(solid) -> list[np.ndarray]:
    """Outline of the solid cut by the plane through its (Z) axis, as (z, r) polylines, r >= 0."""
    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    sec = BRepAlgoAPI_Section(solid.wrapped, gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)))
    sec.Build()
    edges = cq.Shape.cast(sec.Shape()).Edges()
    out = []
    for e in edges:
        n = max(8, int(e.Length() / 0.02))
        pts = np.array([e.positionAt(i / n).toTuple() for i in range(n + 1)])
        if pts[:, 0].mean() <= 1e-9:
            continue  # the mirrored half
        out.append(np.c_[pts[:, 2], np.hypot(pts[:, 0], pts[:, 1])])
    return out


def _sample_ring(poly, step=0.02) -> np.ndarray:
    ring = poly.exterior
    n = max(50, int(ring.length / step))
    return np.array([ring.interpolate(i / n, normalized=True).coords[0] for i in range(n)])


def profile_deviation(drawn_poly, solid, intended: float = 0.0) -> dict:
    """PASS: within 0.1 mm of the drawn outline.  CHECK: further off, but no more than the dimensions
    and callouts asked for (``intended``).  FAIL: a difference nothing on the drawing explains."""
    lines = model_section(solid)
    if not lines or drawn_poly is None:
        return {"status": "UNVERIFIED", "reason": "no section to compare"}
    model_pts = np.vstack(lines)
    drawn_pts = _sample_ring(drawn_poly)
    drawn_pts = drawn_pts[drawn_pts[:, 1] > 1e-6]  # the axis line of a solid part is not an outline
    # the drawn view may sit at another z origin: align on the axial extents
    dz = (model_pts[:, 0].min() + model_pts[:, 0].max()) / 2 - (drawn_pts[:, 0].min() + drawn_pts[:, 0].max()) / 2
    drawn_pts = drawn_pts + np.array([dz, 0.0])
    d1, _ = cKDTree(model_pts).query(drawn_pts)  # drawn -> model
    d2, _ = cKDTree(drawn_pts).query(model_pts)  # model -> drawn
    worst = drawn_pts[int(np.argmax(d1))]
    worst2 = model_pts[int(np.argmax(d2))]
    dmax = float(max(d1.max(), d2.max()))
    return {
        "status": "PASS" if dmax <= PROFILE_TOL_MM else "CHECK" if dmax <= intended + PROFILE_TOL_MM else "FAIL",
        "explained_by_callouts_mm": round(float(intended), 4),
        "max_mm": round(dmax, 4),
        "p95_mm": round(float(np.percentile(np.r_[d1, d2], 95)), 4),
        "mean_mm": round(float(np.r_[d1, d2].mean()), 4),
        "worst_at_zr": [round(float(v), 3) for v in (worst if d1.max() >= d2.max() else worst2)],
        "share_within_0.01mm": round(float(np.mean(np.r_[d1, d2] <= 0.01)), 4),
        "z_shift_mm": round(float(dz), 4),
        "_drawn": drawn_pts,
        "_model": lines,
    }


# ----------------------------------------------------------------------------- dimensions
def _model_features(solid):
    from core.validate.remeasure import measure_faces

    faces = measure_faces(solid)
    dia = sorted({round(2 * f.radius, 5) for f in faces if f.kind == "cylinder" and f.radius})
    planes = sorted({round(f.z, 5) for f in faces if f.kind == "plane" and f.z is not None})
    # every axial position a face starts or ends at (planes, cylinder ends, cones, fillets)
    zs = sorted({round(v, 5) for f in faces for v in (f.z_min, f.z_max) if v is not None} | set(planes))
    mid = (zs[0] + zs[-1]) / 2 if zs else 0.0
    pairs = {round(abs(a - b), 5) for i, a in enumerate(zs) for b in zs[i + 1 :]}
    lengths = sorted(pairs | {round(abs(a - mid), 5) for a in zs})  # some are measured from the centre line
    radii = sorted({round(f.radius, 5) for f in faces if f.kind == "torus" and f.radius})
    cones = [f for f in faces if f.kind == "cone"]
    legs, angles = set(), set()
    for f in cones:
        if f.z_min is None or f.r_min is None:
            continue
        a, b = abs(f.z_max - f.z_min), abs(f.r_max - f.r_min)
        legs.update({round(a, 5), round(b, 5)})
        if a > 1e-9 or b > 1e-9:
            t = math.degrees(math.atan2(a, b))  # from radial
            angles.update({round(t, 4), round(90 - t, 4), round(2 * t, 4), round(180 - 2 * t, 4)})
    return {
        DimKind.DIAMETER: dia,
        DimKind.LINEAR: lengths,
        DimKind.RADIUS: radii,
        DimKind.CHAMFER: sorted(legs),
        DimKind.ANGLE: sorted(angles),
    }


def check_dimensions(dims, used: dict, solid, general_tol: float = 0.1) -> list[dict]:
    feats = _model_features(solid)
    rows = []
    for k, d in enumerate(dims):
        pd = d.parsed
        if pd.value is None or pd.kind not in feats:
            continue
        vals = np.array(feats[pd.kind])
        if pd.lower is not None and pd.upper is not None:
            lo, hi, how = pd.lower, pd.upper, "limits"
        elif pd.limit_kind == "MIN":
            lo, hi, how = pd.value, math.inf, "MIN"
        elif pd.limit_kind == "MAX":
            lo, hi, how = -math.inf, pd.value, "MAX"
        else:
            g = 1.0 if pd.kind == DimKind.ANGLE else general_tol
            lo, hi, how = pd.value - g, pd.value + g, f"±{g:g} (no tolerance on the callout)"
        row = {"text": d.raw, "kind": pd.kind.value, "lower": lo, "upper": hi, "basis": how, "drove": used.get(k, "")}
        linked = row["drove"] not in ("", "not used")
        if not linked:
            # A model length that happens to equal the number proves nothing: do not call it verified.
            row.update(status="UNVERIFIED", measured=None, why="not tied to a feature of the model")
        elif not len(vals):
            row.update(status="UNVERIFIED", measured=None, why="no model feature of this kind")
        else:
            inside = vals[(vals >= lo - 1e-6) & (vals <= hi + 1e-6)]
            near = float(vals[np.argmin(np.abs(vals - pd.value))])
            if len(inside):
                m = float(inside[np.argmin(np.abs(inside - pd.value))])
                row.update(status="PASS", measured=round(m, 4))
            else:
                row.update(status="FAIL", measured=round(near, 4), why="nearest model feature is outside the limits")
        if pd.is_reference:
            row["basis"] += ", reference"
        if pd.is_basic:
            row["basis"] += ", basic"
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- mass
def stated_mass_kg(page) -> float | None:
    from core.analysis.titleblock import group_rows, parse_mass_kg

    return parse_mass_kg([r.text for r in group_rows(page.texts)])


# ----------------------------------------------------------------------------- all
def verify(res, page=None) -> dict:
    """Strict check of a ConversionResult against its drawing.  Returns a JSON-able dict
    (plus private '_' keys holding arrays for plotting)."""
    solid = res.solid
    out: dict = {}
    solids = solid.Solids() if hasattr(solid, "Solids") else [solid]
    out["solid"] = {
        "status": "PASS" if solid.isValid() and len(solids) == 1 else "FAIL",
        "valid": bool(solid.isValid()),
        "solids": len(solids),
        "volume_mm3": round(solid.Volume(), 3),
    }
    sec = res.section
    out["profile"] = profile_deviation(getattr(sec, "drawn_profile", None), solid, getattr(sec, "intended_shift", 0.0))
    dims = check_dimensions(sec.dims if sec else [], sec.used if sec else {}, solid)
    out["dimensions"] = dims
    n = {s: sum(1 for r in dims if r["status"] == s) for s in ("PASS", "FAIL", "UNVERIFIED")}
    out["dimension_summary"] = n
    mass_model = res.checks.get("mass_kg")
    stated = stated_mass_kg(page) if page is not None else res.checks.get("title_block_mass_kg")
    if mass_model and stated:
        diff = 100 * (mass_model - stated) / stated
        out["mass"] = {
            "status": "PASS" if abs(diff) <= MASS_TOL_PCT else "CHECK",
            "model_kg": round(mass_model, 4),
            "drawing_kg": stated,
            "diff_pct": round(diff, 2),
        }
    else:
        out["mass"] = {"status": "UNVERIFIED", "model_kg": mass_model, "drawing_kg": stated}
    fails = out["solid"]["status"] == "FAIL" or out["profile"]["status"] == "FAIL" or n["FAIL"] > 0
    checks = [out["profile"]["status"]]
    if stated is not None:  # a sheet that states no weight is not a doubt about the model
        checks.append(out["mass"]["status"])
    if not n["PASS"]:
        checks.append("CHECK")
    out["verdict"] = "FAIL" if fails else ("PASS" if all(c == "PASS" for c in checks) else "PASS WITH CHECKS")
    return out
