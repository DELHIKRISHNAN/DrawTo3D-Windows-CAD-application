"""Verdict on a model that was built from the drawn views instead of from a section and its dimensions.

Two things are compared with the sheet, both on the finished solid: its projected edges with the drawn lines
(core.validate.view_check), and every number printed on the sheet with the sizes of the solid.
"""

from __future__ import annotations

import logging
import math
import re

import numpy as np

from core.models.dimension import DimKind

log = logging.getLogger(__name__)
SAME = 0.002  # mm: a printed size and the same size of the model
FINE = 0.65  # px: an edge this near to the middle of its line lies on it
WRONG = 1.1  # px: and one further away than this is at another place
GAP = 10  # px of an edge without its line, or of an outline that the model does not have


def judge_views(views, k_of, fine: float = FINE, wrong: float = WRONG, scan: bool = False) -> tuple[str, list[str]]:
    """(PASS | CHECK | FAIL, sentences)"""
    status, notes = "PASS", []
    for v in views:
        k = k_of(v)
        far = [o for o in v.offs if o[0] * k > fine]
        lost = [g for g in v.not_drawn if g[0] * k > GAP]
        extra = [g for g in v.not_built if g[0] * k > GAP]
        if lost or v.drawn < 0.97:
            status = "FAIL"
            notes.append(f"{v.name.capitalize()}: {100 * (1 - v.drawn):.1f}% of the model's visible edges are not drawn there.")
        if extra or v.known < 0.96:
            status = "FAIL"
            notes.append(
                f"{v.name.capitalize()}: an outline of {max([e[0] for e in extra], default=0):.1f} mm is not in the model."
            )
        if v.lost:
            status = "FAIL"
            size = f"{v.lost[0][0]:.1f} mm long"
            notes.append(f"{v.name.capitalize()}: {len(v.lost)} edge(s) of the model, up to {size}, have no line there.")
        if v.blind and v.blind[0][0] * k >= 5 and not scan:
            status = "CHECK" if status == "PASS" else status
            notes.append(
                f"{v.name.capitalize()}: {len(v.blind)} short edge(s), up to {v.blind[0][0]:.1f} mm, lie too close to other "
                "lines to be measured."
            )
        if v.bold < 0.97:
            status = "FAIL"
            notes.append(f"{v.name.capitalize()}: edges that are visible on the model are drawn as hidden ones.")
        if v.hidden < 0.97:
            status = "CHECK" if status == "PASS" else status
            notes.append(f"{v.name.capitalize()}: {100 * (1 - v.hidden):.0f}% of the model's hidden edges are not drawn.")
        if far:
            worst = far[0][0]
            bad = worst * k > wrong
            status = "FAIL" if bad else "CHECK" if status == "PASS" else status
            notes.append(
                f"{v.name.capitalize()}: {len(far)} edge(s) lie up to {worst:.2f} mm beside their line"
                + ("." if bad else "; a small bevel, or a size that is not printed, may explain it.")
            )
    return status, notes


def sizes_of(solid, segments=()) -> dict[str, np.ndarray]:
    """Every size of a solid a drawing may state: {diameter, radius, linear, angle}"""
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cone, GeomAbs_Line, GeomAbs_Plane, GeomAbs_Torus

    dia, rad, lin, ang = set(), set(), set(), set()
    places = [set(), set(), set()]
    centres, lines = set(), []
    for v in solid.Vertices():
        for s, c in zip(places, v.toTuple(), strict=True):
            s.add(round(c, 4))
    for e in solid.Edges():
        c = BRepAdaptor_Curve(e.wrapped)
        if c.GetType() == GeomAbs_Circle:
            q, n = c.Circle().Location(), c.Circle().Axis().Direction()
            rad.add(round(c.Circle().Radius(), 4))
            dia.add(round(2 * c.Circle().Radius(), 4))
            at = (q.X(), q.Y(), q.Z())
            for s, x, d in zip(places, at, (n.X(), n.Y(), n.Z()), strict=True):
                s.add(round(x, 4))
                if abs(d) < 1e-6 and abs(n.Z()) > 0.999:  # the rim of a round shape
                    s |= {round(x - c.Circle().Radius(), 4), round(x + c.Circle().Radius(), 4)}
            centres.add((round(at[0], 4), round(at[1], 4)))
        elif c.GetType() == GeomAbs_Line:
            lin.add(round(e.Length(), 4))
            a, b = np.array(e.startPoint().toTuple()), np.array(e.endPoint().toTuple())
            if np.hypot(*(b - a)[:2]) > 1e-6 and abs(b[2] - a[2]) < 1e-6:
                d = (b - a)[:2] / np.hypot(*(b - a)[:2])
                lines.append((d, a[:2]))
    for f in solid.Faces():
        s = BRepAdaptor_Surface(f.wrapped)
        if s.GetType() == GeomAbs_Torus:
            rad.add(round(s.Torus().MinorRadius(), 4))
            widest = s.Torus().MajorRadius() + s.Torus().MinorRadius()
            b = f.BoundingBox()
            if abs(b.xlen - 2 * widest) < 0.01 or abs(b.ylen - 2 * widest) < 0.01:  # its rim is a silhouette, not an edge
                dia.add(round(2 * widest, 4))
        elif s.GetType() == GeomAbs_Cone:
            a = abs(math.degrees(s.Cone().SemiAngle()))
            ang |= {round(x, 3) for x in (a, 90 - a, 2 * a, 180 - 2 * a)}
        elif s.GetType() == GeomAbs_Plane:
            a = math.degrees(math.acos(min(abs(s.Plane().Axis().Direction().Z()), 1.0)))
            if 0.1 < a < 89.9:
                ang |= {round(a, 3), round(90 - a, 3)}
    for s in places:
        v = np.array(sorted(s))
        s |= {float(v[0] + v[-1]) / 2} if len(v) else set()  # some are measured from the middle
        v = np.array(sorted(s))
        lin |= set(np.round(np.abs(v[:, None] - v[None, :]).ravel(), 4))
    q = np.array(sorted(centres)).reshape(-1, 2)[:150]
    gaps = set(np.round(np.hypot(*(q[:, None] - q[None, :]).reshape(-1, 2).T), 4))
    lin |= gaps
    dia |= gaps | {round(2 * float(np.hypot(*c)), 4) for c in centres}  # circles that holes lie on
    for i, (d, a) in enumerate(lines[:300]):  # across flats, widths of slanted slots
        for e, b in lines[i + 1 : 300]:
            if abs(d[0] * e[1] - d[1] * e[0]) < 1e-6:
                lin.add(round(abs(float((b - a) @ np.array([-d[1], d[0]]))), 4))
    out = {"diameter": dia, "radius": rad, "linear": lin | dia, "angle": ang}
    return {n: np.array(sorted(x for x in v if x > 1e-3)) for n, v in out.items()}


def _row(text: str, kind: str, value: float, have: np.ndarray, lower=None, upper=None) -> dict:
    near = float(have[np.argmin(np.abs(have - value))]) if len(have) else None
    places = len(f"{value:g}".partition(".")[2])
    same = 0.02 if kind == "angle" else 0.0051 if places == 2 else SAME  # half of 20.25 is printed as 10.12
    row = {
        "text": text,
        "kind": kind,
        "lower": lower if lower is not None else value,
        "upper": upper if upper is not None else value,
    }
    row |= {"basis": "printed", "target": value, "printed": True, "confirmed_by_user": False, "drove": "", "measured": None}
    if near is not None and abs(near - value) <= same:
        row |= {"status": "PASS", "measured": round(near, 4), "drove": "found among the sizes of the finished model"}
    else:
        row |= {"status": "UNVERIFIED", "why": "no size of the model; it may be misread, or belong to a note"}
    return row


def _finish(out: dict, status: str, solid) -> dict:
    n = {s: sum(1 for r in out["dimensions"] if r["status"] == s) for s in ("PASS", "CHECK", "FAIL", "UNVERIFIED")}
    out["dimension_summary"] = n
    ok = solid.isValid() and len(solid.Solids()) == 1
    out["solid"] = {"status": "PASS" if ok else "FAIL", "solids": len(solid.Solids()), "valid": bool(solid.isValid())}
    if status == "FAIL" or not ok:
        out["verdict"] = "FAIL"
    else:
        clean = status == "PASS" and n["PASS"] and not n["UNVERIFIED"] and not out["view_notes"] and not out["unprinted"]
        out["verdict"] = "PASS" if clean else "PASS WITH CHECKS"
    return out


def _picture(views, status: str) -> dict:
    """The views as drawn with the edges of the model on top, for the plot of the Check tab"""
    flip = np.array([1.0, -1.0])
    drawn = [v.picture[0] * flip for v in views if len(v.picture[0])]
    spots = [q for v in views for q in (v.lost[:1] or v.not_drawn[:1] or v.not_built[:1])]
    spots = [q for q in spots if q[0] > 0] or [q for v in views for q in v.offs[:1]]
    worst = max(spots, default=None)
    return {
        "status": status,
        "worst_at_zr": [float(worst[1]), -float(worst[2])] if worst else None,
        "_drawn": np.vstack(drawn) if drawn else None,
        "_model": [q * flip for v in views for q in v.picture[1]],
    }


def _views_row(views) -> list[dict]:
    return [
        {
            "view": v.name,
            "edges_drawn": round(float(v.drawn), 4),
            "hidden_edges_drawn": round(float(v.hidden), 4),
            "outlines_in_model": round(float(v.known), 4),
            "largest_offset_mm": round(float(v.offs[0][0]), 3) if v.offs else None,
            "edges_measured": len(v.offs),
            "edges_not_measured": len(v.blind),
        }
        for v in views
    ]


def verify_plate(p) -> dict:
    """A plate or block (core.analysis.plate.Plate with its solid) against its three views and its numbers"""
    from core.validate.view_check import check_plate

    views = check_plate(p)
    status, notes = judge_views(views, lambda v: p.k)
    have = sizes_of(p.body)
    every = np.unique(np.concatenate([have["linear"], have["radius"]]))
    whole = [n for n in p.numbers if n >= 1]
    cut = {n for n in whole if any(m != n and f"{m:g}".startswith(f"{n:g}") and "." in f"{n:g}" for m in whole)}
    big = p.body.BoundingBox().DiagonalLength
    rows = [_row(f"{n:g}", "size", n, every) for n in whole if n not in cut and n <= 1.05 * big]
    for r in rows:  # the small sizes of a solid are many, one of them agrees with any number: its place counts too
        if r["target"] in p.unmatched and r["status"] == "PASS":
            r |= {"status": "UNVERIFIED", "measured": None, "drove": "", "why": "no size between two edges of the model"}
    also = {f"{n:g}" for n in p.also}
    once = [
        r["text"]
        for r in rows
        if r["status"] != "PASS" and p.also and not any(r["text"].startswith(a) for a in also if len(a) > 1)
    ]
    rows = [r for r in rows if r["text"] not in once]  # two readings of the sheet do not agree on it
    # a number under 5 that is nowhere in the model is mostly a tolerance, a count or a piece of a symbol
    rows = [r for r in rows if r["status"] == "PASS" or r["target"] >= 2]
    unit = {"diameter": "Ø", "radius": "R", "linear": ""}
    said = {r["target"] for r in rows if r["status"] == "PASS"} | set(p.also)
    follows = {round(a + f * b, 4) for a in said for b in said for f in (-2, -1, 1, 2)}
    left = [s for s in p.sizes if not s.printed and s.value and round(float(s.value), 4) not in said | follows]
    unprinted = sorted({f"{unit[s.kind]}{float(s.value):g}" for s in left})
    out = {
        "views": _views_row(views),
        "profile": _picture(views, status),
        "view_notes": notes,
        "dimensions": rows,
        "unprinted": unprinted,
        "read_once": once,
    }
    return _finish(out, status, p.body)


def holes_left(page, solid) -> list[str]:
    """Circles beside the axis in the end view of a sheet that the model has nothing for.  The end view is where several
    circles of the model lie around one centre, the outside one at a usual scale."""
    from core.analysis.circles import find_circles
    from core.validate.view_check import RATIOS

    radii = sizes_of(solid)["radius"]
    rims = [(e.arcCenter(), e.radius()) for e in solid.Edges() if e.geomType() == "CIRCLE"]
    rims = np.array([(math.hypot(c.x, c.y), r) for c, r in rims]).reshape(-1, 2)
    drawn = find_circles(page, least=1.2)
    for x, y, rs in drawn:
        k = radii.max() / max(rs)  # mm of the part in a mm of the sheet
        fit = [r for r in rs if np.abs(radii - r * k).min() < 0.2]
        if len(fit) < 2 or min(abs(q / k - 1) for q in RATIOS) > 0.015:
            continue
        out = []
        for a, b, more in drawn:
            far = math.hypot(a - x, b - y) * k
            if 1.0 < far < radii.max() and not (np.abs(rims - (far, more[0] * k)).max(1) < 0.4).any():
                out += [f"Ø{2 * r * k:.3g} at {far:.3g} mm from the axis" for r in more[:1] if far + r * k < radii.max() + 0.3]
        return out
    return []


def _circles_left(page, view, mm: float, radii) -> list[str]:
    """Circles of the end view that are no edge of the model"""
    from core.analysis.circles import find_circles

    k = view.scale * mm  # sheet mm in a mm of the part
    x, y = view.middle[0] * mm, view.middle[1] * mm
    big, out = float(radii.max()), []
    for cx, cy, drawn in find_circles(page):
        far = math.hypot(cx - x, cy - y) / k
        for r in (r / k for r in drawn):
            if far + r > big + 0.5:
                continue
            if far > 0.8 or np.abs(radii - r).min() > max(0.4, 0.012 * r):
                out.append(f"Ø{2 * r:.3g}" + (f" {far:.3g} mm beside the axis" if far > 0.8 else ""))
    return out


def verify_ring(solid, segments, page, ball: float = 0.0) -> dict | None:
    """A turned part built from its views against the section and end view of a scan; None when they are not found"""
    from core.analysis.dim_parse import NotADimension, parse_dim_text
    from core.validate.drawing_check import over_balls
    from core.validate.view_check import check_ring

    if page._grey is None:
        return None
    gray, mm = page._grey
    views = check_ring(solid, gray, mm)
    if not any(v.name == "section" for v in views) or min(v.drawn for v in views) < 0.97:
        return None
    scale = {v.name: v.scale for v in views}
    status, notes = judge_views(views, lambda v: scale[v.name], 1.2, 1.7, True)  # a scan: one px is the best it shows
    if len(views) < 2:
        status = "CHECK" if status == "PASS" else status
        notes.append("Only the section was found on the sheet, not the end view.")
    have = sizes_of(solid)
    extra = [q for v in views if v.name == "end view" for q in _circles_left(page, v, mm, have["radius"])]
    if extra:
        status = "CHECK" if status == "PASS" else status
        notes.append("Drawn in the end view, but not in the model: circle " + ", ".join(extra) + ".")
    over = over_balls(segments, ball) if ball else None
    rows, seen = [], set()
    for t in page.texts:
        text = re.sub(r"^(\d{1,2})\? ?(?=[RØ\d])", r"\1X ", t.text)  # the X of "2X" is hard to tell on a scan
        try:
            d = parse_dim_text(text)
        except NotADimension:
            continue
        kinds = {DimKind.DIAMETER: "diameter", DimKind.RADIUS: "radius", DimKind.LINEAR: "linear", DimKind.ANGLE: "angle"}
        if d.value is None or d.kind not in kinds or (d.kind, d.value) in seen:
            continue
        if d.kind == DimKind.LINEAR and ("." not in text or d.value < 1):  # item numbers, grid marks
            continue
        if ball and abs(d.value - ball) < 1e-6:  # the gauge ball is no part of the pulley
            continue
        seen.add((d.kind, d.value))
        row = _row(text, kinds[d.kind], d.value, have[kinds[d.kind]], d.lower, d.upper)
        if row["status"] != "PASS" and over is not None and abs(over - d.value) <= 0.01:
            row |= {"status": "PASS", "measured": round(over, 4), "drove": f"Ø over gauge balls {ball:g}", "why": ""}
        rows.append(row)
    out = {
        "views": _views_row(views),
        "profile": _picture(views, status),
        "view_notes": notes,
        "dimensions": rows,
        "unprinted": [],
    }
    return _finish(out, status, solid)
