"""Flats milled on the end of a turned part.

The end view shows each flat as a chord of the outer circle, a side view or the section shows how deep it goes.
A flat is built only when both agree; its sizes are the printed ones where the sheet prints them."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from core.models.dimension import DimKind
from core.models.drawing import Page
from core.models.recipe import Cut

log = logging.getLogger(__name__)


@dataclass
class _Chord:
    normal: tuple[float, float]  # outward, on the sheet
    wall: float  # distance of the flat from the axis, mm
    bevel: float = 0.0
    relief: float = 0.0  # width of the groove at its foot


@dataclass
class FlatSize:
    """A printed size a flat was built with"""

    dim: int
    what: str  # across | from the far side | depth | relief | relief depth
    cut: int
    target: float
    drawn: float = field(default=0.0)


def add_flats(sec, page: Page) -> list[Cut]:
    """Puts the flats into ``sec.part``"""
    if page.scanned or sec.measured or any(c.shape == "flat" for c in sec.part.cuts):
        return []
    k = sec.scale
    lines, arcs = _ink(page)
    if not len(lines):
        return []
    z0, z1 = (f(q.start[0] for q in sec.part.segments) for f in (min, max))
    for radius, ends in _end_radii(sec.part, z0, z1):
        for centre in _centres(arcs, radius * k):
            chords = _chords(lines, centre, radius, k)
            if not chords:
                continue
            bore = _bore_direction(sec, arcs, centre, k)
            if bore is None:
                continue
            got = [(c, _depth(sec, lines, c, bore, radius, k, ends, z1 - z0)) for c in chords]
            if not all(d for _, d in got):
                log.debug("Flats without a depth in the side views: %s", got)
                continue
            return _build(sec, got, bore, radius)
    return []


def _ink(page: Page):
    """(outline pieces as an (n, 4) array, [(centre, radius, share of the circle)])"""
    from core.analysis.end_views import _outline_width, _round

    page = _round(page)
    wide = _outline_width(page)
    lines, arcs = [], {}
    for s in page.segments:
        if s.dashed or s.width < wide:
            continue
        if s.radius and s.center:
            key = (round(s.center[0] * 5), round(s.center[1] * 5), round(s.radius * 10))
            p = np.asarray(s.points, float)
            length = float(np.hypot(*np.diff(p, axis=0).T).sum())
            c, r, n = arcs.get(key, (s.center, s.radius, 0.0))
            arcs[key] = (c, r, n + length / (2 * math.pi * s.radius))
        else:
            lines += [(*a, *b) for a, b in zip(s.points, s.points[1:], strict=False)]
    return np.array(lines, float).reshape(-1, 4), list(arcs.values())


def _end_radii(part, z0: float, z1: float):
    """[(radius of the outside at an end, which ends have it)]"""
    found: dict[float, list[str]] = {}
    for name, z in (("left", z0), ("right", z1)):
        near = []  # the outside just behind the bevel of that end
        for s in part.segments:
            if abs(s.start[1] - s.end[1]) < 1e-6 and s.start[1] > 1 and abs(s.start[0] - s.end[0]) > 0.5:
                near.append((min(abs(s.start[0] - z), abs(s.end[0] - z)), s.start[1]))
        if near and min(near)[0] < 0.2 * (z1 - z0):
            found.setdefault(round(min(near)[1], 4), []).append(name)
    return sorted(found.items(), key=lambda f: -len(f[1]))


def _centres(arcs, r: float):
    seen: list[tuple[float, float]] = []
    for c, q, share in arcs:
        if abs(q - r) < 0.01 * r + 0.03 and share > 0.2 and all(math.dist(c, o) > 0.3 for o in seen):
            seen.append(c)
    return seen


def _chords(lines, centre, radius: float, k: float) -> list[_Chord]:
    a, b = (lines[:, :2] - centre) / k, (lines[:, 2:] - centre) / k
    d = b - a
    long = np.hypot(*d.T)
    ra, rb = np.hypot(*a.T), np.hypot(*b.T)
    ok = (long > 0.4 * radius) & (abs(ra - rb) < 0.05) & (ra < radius + 0.05) & (ra > 0.85 * radius)
    rows = []
    for p, v, n, r in zip(a[ok], d[ok], long[ok], ra[ok], strict=True):
        normal = np.array([-v[1], v[0]]) / n
        away = float(p @ normal)
        if abs(away) > 0.05 * radius:
            rows.append((normal * math.copysign(1, away), abs(away), r))
    out: list[_Chord] = []
    used = [False] * len(rows)
    for i, (n, _, _) in enumerate(rows):
        if used[i]:
            continue
        same = [j for j, q in enumerate(rows) if not used[j] and q[0] @ n > math.cos(math.radians(0.5))]
        for j in same:
            used[j] = True
        full = sorted({round(rows[j][1], 3) for j in same if abs(rows[j][2] - radius) < 0.03})
        less = sorted({round(rows[j][1], 3) for j in same if abs(rows[j][2] - radius) >= 0.03})
        if not full or len(full) > 2 or len(less) > 1:
            return []  # something else than plain flats
        wall = full[0]
        bevel = wall - less[0] if less else 0.0
        relief = full[1] - wall if len(full) == 2 else 0.0
        if not -1e-6 <= bevel < 2 or relief > 3:
            return []
        out.append(_Chord((float(n[0]), float(n[1])), wall, bevel, relief))
    return out


def _bore_direction(sec, arcs, centre, k: float):
    """Unit vector on the sheet from the axis to the off-centre bore: +X of the model.  Without one, any will do."""
    off = sec.part.bore_offset if sec.part.bore is not None else 0.0
    if not off:
        return (1.0, 0.0)
    for c, _, share in arcs:
        v = ((c[0] - centre[0]) / k, (c[1] - centre[1]) / k)
        if share > 0.5 and abs(math.hypot(*v) - off) < 0.06:
            return (v[0] / math.hypot(*v), v[1] / math.hypot(*v))
    return None


def _depth(sec, lines, c: _Chord, bore, radius: float, k: float, ends: list[str], length: float):
    """(end, depth, depth of the groove at the foot) from a view that shows the shoulder of the flat"""
    along = abs(c.normal[0] * bore[0] + c.normal[1] * bore[1])
    outer = c.wall + c.relief
    x0, y0, x1, y1 = sec.view_bbox
    for upright in (True, False):  # direction of the axis on the sheet
        u, v = (0, 1) if upright else (1, 0)
        level = lines[np.abs(lines[:, v] - lines[:, v + 2]) < 0.02]
        a, b = np.minimum(level[:, u], level[:, u + 2]), np.maximum(level[:, u], level[:, u + 2])
        at = level[:, v]
        for reach in {round(outer, 4), round(outer / along, 4) if along > 0.3 else round(outer, 4)}:
            if reach > radius - 0.05:
                continue
            for i in np.flatnonzero(np.abs((b - a) / k - (radius - reach)) < 0.03):
                for side in (1, -1):  # on which side of the axis the shoulder lies
                    axis = (b[i] - side * radius * k) if side > 0 else (a[i] + radius * k)
                    inner = reach - (c.relief + c.bevel) * (reach / outer)
                    edge = axis + side * inner * k  # where the end face stops
                    face = np.abs((b if side > 0 else a) - edge) < 0.06 * k
                    for j in np.flatnonzero(face & (np.abs(at - at[i]) > 0.15 * k) & (np.abs(at - at[i]) < 0.5 * length * k)):
                        if (b[j] - a[j]) < 0.3 * k:
                            continue
                        h = (at[i] - at[j]) / k  # > 0: the end lies above it on the sheet
                        end = _which_end(sec, upright, h, axis, at[j], ends, (x0, y0, x1, y1), k)
                        if not end or not _wall_drawn(lines, u, v, axis + side * reach / outer * c.wall * k, at[i], at[j], c, k):
                            continue
                        foot = 0.0
                        if c.relief:
                            lo, hi = sorted((axis + side * c.wall * k, axis + side * outer * k))
                            deep = [
                                abs(at[m] - at[j]) / k
                                for m in np.flatnonzero((np.abs(a - lo) < 0.03 * k) & (np.abs(b - hi) < 0.03 * k))
                                if (at[m] - at[i]) * h > 0
                            ]
                            foot = min(deep, default=0.0)
                            if not foot:
                                continue
                        return end, abs(h), foot
    return None


def _wall_drawn(lines, u: int, v: int, where: float, shoulder: float, end: float, c: _Chord, k: float) -> bool:
    """The flat itself is a line along the axis between the shoulder and the end"""
    up = lines[(np.abs(lines[:, u] - lines[:, u + 2]) < 0.02) & (np.abs(lines[:, u] - where) < 0.05 * k + 0.02)]
    lo, hi = sorted((shoulder, end))
    a, b = np.minimum(up[:, v], up[:, v + 2]), np.maximum(up[:, v], up[:, v + 2])
    return bool(np.any((a < lo + (c.bevel + 0.1) * k) & (b > hi - (c.bevel + 0.1) * k)))


def _which_end(sec, upright: bool, h: float, axis: float, at: float, ends: list[str], box, k: float) -> str | None:
    if len(ends) == 1:  # only one end of the part has that outside
        return ends[0]
    x0, y0, x1, y1 = box
    inside = (x0 - 0.5 < axis < x1 + 0.5 and y0 - 0.5 < at < y1 + 0.5) if upright else (y0 - 0.5 < axis < y1 + 0.5)
    beside = (abs(at - (y0 if h > 0 else y1)) < 0.3) if upright else (abs(at - (x0 if h > 0 else x1)) < 0.3)
    if (y1 - y0 > x1 - x0) != upright and not inside or not beside:
        return None
    if upright:  # up the sheet is the positive direction
        return "right" if h > 0 else "left"
    return "left" if h > 0 else "right"


def _build(sec, got, bore, radius: float) -> list[Cut]:
    dims = sec.dims
    free = {
        i: d.parsed
        for i, d in enumerate(dims)
        if (i not in sec.used or not sec.used[i] or "taper" in sec.used[i])
        and d.parsed.value
        and d.parsed.kind in (DimKind.LINEAR, DimKind.CHAMFER, DimKind.ANGLE)
    }

    def printed(value: float, kind=DimKind.LINEAR):
        fit = [(abs(p.value - value), i) for i, p in free.items() if p.kind == kind and abs(p.value - value) < 0.06]
        return min(fit)[1] if fit else None

    cuts, sizes = [], []
    for n, (c, (end, depth, foot)) in enumerate(got):
        at = len(sec.part.cuts) + n
        wall = c.wall
        paired = any(
            o is not c and abs(o.wall - c.wall) < 0.03 and o.normal[0] * c.normal[0] + o.normal[1] * c.normal[1] < -0.999
            for o, _ in got
        )
        for what, drawn, back in (
            (("across", 2 * wall, lambda v: v / 2),) if paired else (("from the far side", radius + wall, lambda v: v - radius),)
        ):
            i = printed(drawn)
            if i is not None:
                wall = back(dims[i].parsed.build)
                sizes.append(FlatSize(i, what, at, dims[i].parsed.build, drawn))
        i = printed(depth)
        if i is not None:
            sizes.append(FlatSize(i, "depth", at, dims[i].parsed.build, depth))
            depth = dims[i].parsed.build
        ends = [q.start[0] for q in sec.part.segments]
        i = printed(max(ends) - min(ends) - depth)
        if i is not None:
            sizes.append(FlatSize(i, "from the other end", at, dims[i].parsed.build, max(ends) - min(ends) - depth))
        width = c.relief
        if width:
            i, j = printed(width), printed(foot)
            if i is not None:
                sizes.append(FlatSize(i, "relief", at, dims[i].parsed.build, width))
                width = dims[i].parsed.build
            if j is not None:
                sizes.append(FlatSize(j, "relief depth", at, dims[j].parsed.build, foot))
                foot = dims[j].parsed.build
        bevel = c.bevel
        i = printed(bevel, DimKind.CHAMFER) if bevel else None
        if i is not None:
            bevel = dims[i].parsed.build
            sizes.append(FlatSize(i, "bevel", at, bevel, c.bevel))
        # sheet -> model: the bore lies on +X; y runs down the sheet, and an end is seen from outside
        cos = c.normal[0] * bore[0] + c.normal[1] * bore[1]
        sin = -(bore[0] * c.normal[1] - bore[1] * c.normal[0])
        if end == "left":
            sin = -sin
        turn = math.degrees(math.atan2(sin, cos))
        square = 90 * round(turn / 90)
        if abs(turn - square) < 0.1:
            turn = square
        else:
            lean = math.degrees(math.atan2(abs(cos), abs(sin)))  # of the flat to the line through both axes
            i = printed(lean) if not paired else None
            if i is None:
                i = printed(lean, DimKind.ANGLE)
            if i is not None:
                turn += math.copysign(1, sin * cos) * (lean - dims[i].parsed.build)
                sizes.append(FlatSize(i, "angle", at, dims[i].parsed.build, lean))
        x, y = (round(f(math.radians(turn)), 9) + 0.0 for f in (math.cos, math.sin))
        cuts.append(
            Cut(
                shape="flat",
                size=round(wall, 4),
                x=x,
                y=y,
                end=end,
                depth=round(depth, 4),
                bevel=round(bevel, 4),
                relief=round(width, 4),
                relief_depth=round(foot, 4),
            )
        )
    sec.part.cuts = [*sec.part.cuts, *cuts]
    sec.flat_sizes = sizes
    for s in sizes:
        sec.used[s.dim] = f"{dims[s.dim].raw} → flat, {s.what} (measured {s.drawn:.3f})"
        sec.part.notes = [n for n in sec.part.notes if not n.startswith(f"{dims[s.dim].raw}: not used")]
    if {"depth", "from the other end"} <= {s.what for s in sizes}:  # together they give the length of the part
        sec.part.notes = [n for n in sec.part.notes if not (n.startswith("Plane at") and _at_an_end(n, sec.part))]
    for c in cuts:
        text = f"Flat {c.size:g} mm from the axis, {c.depth:g} mm deep"
        if c.relief:
            text += f", with a groove {c.relief:g} mm wide down to {c.relief_depth:g} mm at its foot"
        if c.bevel:
            text += f", edge {c.bevel:g} x 45°"
        sec.part.info.append(text + ": the end view and the side view agree.")
    return cuts


def _at_an_end(note: str, part) -> bool:
    z = float(note.split("z=")[1].split(" ")[0])
    ends = [s.start[0] for s in part.segments]
    return min(abs(z - min(ends)), abs(z - max(ends))) < 0.02


def measure_flats(solid, part) -> list[dict]:
    """What the finished solid has for each flat of the recipe: {what: size}, {} for other cuts"""
    planes = []
    for f in solid.Faces():
        if f.geomType() == "PLANE":
            n, c, b = f.normalAt(), f.Center(), f.BoundingBox()
            planes.append((n.x, n.y, n.z, c.x * n.x + c.y * n.y, c.z, c.x, c.y, b.zmin, b.zmax))
    low, high = min(p[7] for p in planes), max(p[8] for p in planes)
    radius = max(s.start[1] for s in part.segments)
    out = []
    for c in part.cuts:
        if c.shape != "flat":
            out.append({})
            continue
        end = high if c.end == "right" else low
        got: dict[str, float] = {}
        mine = [p for p in planes if abs(p[2]) < 1e-6]
        walls = [p for p in mine if p[0] * c.x + p[1] * c.y > 0.99999]
        if walls:
            w = min(walls, key=lambda p: abs(p[3] - c.size))
            got["wall"] = w[3]
            got["angle"] = math.degrees(math.atan2(abs(w[0]), abs(w[1])))
            others = [p for p in mine if p[0] * c.x + p[1] * c.y < -0.99999 and p[3] > 0]
            if others:
                got["across"] = w[3] + max(p[3] for p in others if abs(p[3]) > 0)
        round_ = [s.start[1] for s in part.segments if abs(s.start[1] - s.end[1]) < 1e-6 and s.start[1] > c.size]
        if "wall" in got and round_:
            got["from the far side"] = got["wall"] + min(round_, key=lambda r: abs(r - radius))
        flat = [p for p in planes if abs(p[2]) > 0.99999 and p[5] * c.x + p[6] * c.y > c.size]
        steps = sorted({round(abs(p[4] - end), 5) for p in flat if abs(p[4] - end) > 1e-6})
        if steps:
            got["depth"] = min(steps, key=lambda v: abs(v - c.depth))
            got["from the other end"] = high - low - got["depth"]
        if c.relief:
            foot = [p for p in planes if abs(p[2]) > 0.99999 and abs(abs(p[4] - end) - c.relief_depth) < 1e-3]
            if foot:
                got["relief depth"] = abs(foot[0][4] - end)
            back = [p for p in mine if p[0] * c.x + p[1] * c.y < -0.99999]
            back = [-p[3] for p in back if -p[3] > c.size]
            if back and "wall" in got:
                got["relief"] = min(back) - got["wall"]
        if c.bevel:
            slant = [p for p in planes if 0.1 < abs(p[2]) < 0.9 and p[0] * c.x + p[1] * c.y > 0]
            if slant:
                got["bevel"] = slant[0][8] - slant[0][7]
        out.append(got)
    return out
