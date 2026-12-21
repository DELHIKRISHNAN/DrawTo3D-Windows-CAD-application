"""A part entered by hand: steps outside and inside, and holes beside the axis.

The way to a model when a sheet cannot be read.  Nothing here is compared with the drawing, and the result says so.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from core.models.recipe import Cut, PartFamily, PartRecipe, ProfileSegment, RevolvedPart

NOT_COMPARED = "The part was entered by hand. It was not compared with the drawing."


class InputError(ValueError):
    """The entered sizes do not describe a part; the text says what to change."""


@dataclass
class Grooves:
    """Belt grooves in the middle of a one-step outside, as pulleys are dimensioned"""

    count: int
    pitch: float
    ball: float  # Ø of the gauge ball
    over: float  # Ø over two balls that lie in a groove
    angle: float
    radius: float  # at the bottom of the grooves and at the tips between them

    def text(self) -> str:
        shape = f"{self.angle:g}°, R{self.radius:g}, Ø{self.over:g} over a ball Ø{self.ball:g}"
        return f"{self.count} grooves, pitch {self.pitch:g}, {shape}"


@dataclass
class PartInput:
    outside: list[tuple[float, float]]  # (Ø, length) from the left end
    inside: list[tuple[float, float]] = field(default_factory=list)  # the same; Ø 0 = solid there
    bore_offset: float = 0.0
    cuts: list[Cut] = field(default_factory=list)
    edges: dict[str, tuple[str, float]] = field(default_factory=dict)  # "left"/"right": ("round" or "chamfer", size)
    grooves: Grooves | None = None
    lead: tuple[float, float] | None = None  # length and angle of the taper at both ends of a plain bore

    @property
    def length(self) -> float:
        return sum(n for _, n in self.outside)


def check(p: PartInput) -> None:
    if not p.outside:
        raise InputError("Enter at least one outside step: its Ø and its length.")
    for d, n in p.outside:
        if not (d > 0 and n > 0):
            raise InputError("Every outside step needs a Ø and a length greater than 0.")
    if any(d < 0 or n <= 0 for d, n in p.inside):
        raise InputError("Every inside step needs a length greater than 0 (Ø 0 means solid).")
    if sum(n for _, n in p.inside) > p.length + 1e-6:
        raise InputError(f"The inside steps are longer than the part ({p.length:g} mm).")
    ends = _ends(p.outside)
    for (a, b), (d, _) in zip(_ends(p.inside), p.inside, strict=True):
        for (u, v), (big, _) in zip(ends, p.outside, strict=True):
            if d and min(b, v) - max(a, u) > 1e-6 and abs(p.bore_offset) + d / 2 >= big / 2 - 1e-6:
                raise InputError(f"The bore Ø{d:g} does not fit inside the step Ø{big:g}.")
    for end, (_, size) in p.edges.items():
        d, n = p.outside[0 if end == "left" else -1]
        both = sum(s for _, s in p.edges.values()) if len(p.outside) == 1 else size
        if size < 0 or both >= n or size >= d / 2:
            raise InputError(f"The edge of {size:g} mm at the {end} end does not fit the step Ø{d:g} x {n:g}.")
    if p.grooves and len(p.outside) != 1:
        raise InputError("Grooves need an outside of one step.")
    for c in p.cuts:
        if c.shape == "boss" and (c.size <= 0 or c.depth <= 0):
            raise InputError("A step beside the axis needs a Ø and a length (its depth) greater than 0.")
        if c.size <= 0 or c.depth < 0:
            raise InputError("Every hole needs a size greater than 0; depth 0 means through.")
        if math.hypot(c.x, c.y) - c.size / 2 > max(d for d, _ in p.outside) / 2 and c.shape != "boss":
            raise InputError(f"The hole at X {c.x:g}, Y {c.y:g} lies outside the part.")


def _corner(p, q, r, size: float):
    """The outline p-q-r with its corner q rounded: (first point, middle, last point) of the arc"""
    u, v = ((a[0] - q[0], a[1] - q[1]) for a in (p, r))
    nu, nv = math.hypot(*u), math.hypot(*v)
    u, v = (u[0] / nu, u[1] / nu), (v[0] / nv, v[1] / nv)
    half = math.acos(max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))) / 2
    away = size / math.tan(half)
    if away > min(nu, nv) + 1e-6:
        raise InputError(f"The radius {size:g} does not fit the grooves.")
    b = (u[0] + v[0], u[1] + v[1])
    nb = math.hypot(*b)
    to = size / math.sin(half) - size
    return (
        (q[0] + u[0] * away, q[1] + u[1] * away),
        (q[0] + b[0] / nb * to, q[1] + b[1] / nb * to),
        (q[0] + v[0] * away, q[1] + v[1] * away),
    )


def _grooved(p: PartInput) -> list[ProfileSegment]:
    """Outline of a grooved ring: the gauge ball touches both flanks, which fixes how deep the grooves are"""
    g, (d, length) = p.grooves, p.outside[0]
    half = math.radians(g.angle / 2)
    bottom = (g.over - g.ball) / 2 - g.ball / 2 / math.sin(half)  # where the flanks would meet
    tip = bottom + g.pitch / 2 / math.tan(half)
    wide = (d / 2 - bottom) * math.tan(half)
    first = length / 2 - (g.count - 1) * g.pitch / 2
    kind, rim = p.edges.get("left", ("round", 0.0))
    corners: list[tuple[tuple[float, float], float]] = [((0.0, 0.0), 0.0)]
    if kind == "chamfer" and rim:
        corners += [((0.0, d / 2 - rim), 0.0), ((rim, d / 2), 0.0)]
    else:
        corners += [((0.0, d / 2), rim)]
    corners.append(((first - wide, d / 2), g.radius))
    for i in range(g.count):
        z = first + i * g.pitch
        corners.append(((z, bottom), g.radius))
        if i < g.count - 1:
            corners.append(((z + g.pitch / 2, tip), g.radius))
    ends = [((length - z, r), size) for (z, r), size in corners[: 4 if kind == "chamfer" and rim else 3]]
    corners += ends[::-1]
    if first - wide <= rim or bottom <= 0:
        raise InputError("The grooves do not fit the width of the part.")
    out, at = [], corners[0][0]
    for i in range(1, len(corners) + 1):
        q, size = corners[i % len(corners)]
        if size:
            a, m, b = _corner(corners[i - 1][0], q, corners[(i + 1) % len(corners)][0], size)
            out.append(ProfileSegment(kind="line", start=at, end=a, face=_face(at, a)))
            out.append(ProfileSegment(kind="arc", start=a, end=b, mid=m, face="torus"))
            at = b
        else:
            out.append(ProfileSegment(kind="line", start=at, end=q, face=_face(at, q)))
            at = q
    return out


def _tapered_bore(segments, d: float, length: float, lead) -> list[ProfileSegment]:
    """The outline with a plain bore that opens at both ends, instead of the closed axis side"""
    n, angle = lead
    r, wide = d / 2, d / 2 + n * math.tan(math.radians(angle))
    body = [s for s in segments if not (s.start[1] < 1e-9 and s.end[1] < 1e-9)]
    first, last = body[0], body[-1]
    if min(first.end[1], last.start[1]) <= wide or 2 * n >= length:
        raise InputError("The taper of the bore does not fit the part.")
    body[0] = first.model_copy(update={"start": (0.0, wide)})
    body[-1] = last.model_copy(update={"end": (length, wide)})
    way = [(length, wide), (length - n, r), (n, r), (0.0, wide)]
    return body + [ProfileSegment(kind="line", start=s, end=e, face=_face(s, e)) for s, e in zip(way, way[1:], strict=False)]


def _ends(steps) -> list[tuple[float, float]]:
    out, z = [], 0.0
    for _, n in steps:
        out.append((z, z + n))
        z += n
    return out


def _face(s, e) -> str:
    return "cylinder" if s[1] == e[1] else "plane" if s[0] == e[0] else "cone"


def _with_edges(outline, edges):
    """The outline with its two outer corners rounded or bevelled, and the middle of each arc by its start."""
    middle = {}
    for end, (kind, r) in edges.items():
        if r <= 0:
            continue
        i = 1 if end == "left" else len(outline) - 2
        (z, y), side = outline[i], 1 if end == "left" else -1
        flat, rim = (z, y - r), (z + side * r, y)
        a, b = (flat, rim) if end == "left" else (rim, flat)
        outline[i : i + 1] = [a, b]
        if kind == "round":
            k = r * (1 - math.sqrt(0.5))
            middle[a] = (z + side * k, y - k)
    return outline, middle


def to_part(p: PartInput) -> RevolvedPart:
    check(p)
    outline = [(0.0, 0.0)]
    for (a, b), (d, _) in zip(_ends(p.outside), p.outside, strict=True):
        if abs(outline[-1][1] - d / 2) > 1e-9:
            outline.append((a, d / 2))
            outline.append((b, d / 2))
        else:
            outline[-1] = (b, d / 2)
    outline.append((p.length, 0.0))
    outline, middle = _with_edges(outline, p.edges)
    segments = [
        (
            ProfileSegment(kind="arc", start=s, end=e, mid=middle[s], face="torus")
            if s in middle
            else ProfileSegment(kind="line", start=s, end=e, face=_face(s, e))
        )
        for s, e in zip(outline, outline[1:] + outline[:1], strict=True)
    ]
    if p.grooves:
        segments = _grooved(p)
    if p.lead and len(p.inside) == 1 and not p.bore_offset:
        segments = _tapered_bore(segments, p.inside[0][0], p.length, p.lead)
        p = replace(p, inside=[])
    bore: list[Cut] = []
    for (a, b), (d, _) in zip(_ends(p.inside), p.inside, strict=True):
        if d and bore and bore[-1].size == d and abs(bore[-1].start + bore[-1].depth - a) < 1e-9:
            bore[-1].depth += b - a
        elif d:
            bore.append(Cut(size=d, x=p.bore_offset, start=a, depth=b - a))
    return RevolvedPart(segments=segments, cuts=[*bore, *p.cuts], source="entered by hand", notes=[NOT_COMPARED])


def steps_of(part: RevolvedPart, most: int = 10) -> PartInput | None:
    """Steps that describe a profile read from a sheet: a start for correcting it by hand."""
    from shapely.geometry import LineString, Polygon

    ring = Polygon([q for s in part.segments for q in ((s.start, s.mid) if s.mid else (s.start,))]).buffer(0)
    levels = sorted({round(s.start[0], 3) for s in part.segments})
    if ring.is_empty or not 2 <= len(levels) <= most + 1:
        return None
    outside, inside = [], []
    for a, b in zip(levels, levels[1:], strict=False):
        hit = ring.intersection(LineString([((a + b) / 2, -1), ((a + b) / 2, 1e4)]))
        if hit.is_empty:
            return None
        _, r0, _, r1 = hit.bounds
        for steps, r in ((outside, r1), (inside, r0)):
            d, n = round(2 * max(r, 0), 3), round(b - a, 3)
            if steps and abs(steps[-1][0] - d) < 0.02:
                steps[-1] = (steps[-1][0], round(steps[-1][1] + n, 3))
            else:
                steps.append((d, n))
    if len(inside) == 1 and inside[0][0] == 0:
        inside = []
    return PartInput(outside=outside, inside=inside, bore_offset=part.bore_offset)


def build_by_hand(doc, given: PartInput, step_path=None, look=None, progress=lambda p: None, cancelled=lambda: False):
    """ConversionResult of an entered part."""
    from core.builders.revolved import BuildError, build_revolved
    from core.pipeline import ConversionResult
    from core.validate.drawing_check import stated_mass_kg
    from core.validate.remeasure import mass_kg, measure_faces

    t0 = time.perf_counter()
    part = to_part(given)
    try:
        solid = build_revolved(part)
    except BuildError as exc:
        raise InputError(f"These sizes do not give one solid part. {exc}") from exc
    progress(50)
    tb = doc.title_block
    recipe = PartRecipe(
        family=PartFamily.REVOLVED,
        source_drawing=doc.source_path,
        title_block=tb,
        revolved=part,
        material=tb.material if tb else None,
    )
    faces = measure_faces(solid)
    checks = {
        "valid": True,
        "volume_mm3": round(solid.Volume(), 4),
        "faces": {k: sum(1 for f in faces if f.kind == k) for k in sorted({f.kind for f in faces})},
        "diameters": sorted({round(2 * f.radius, 4) for f in faces if f.kind == "cylinder"}),
    }
    reason = NOT_COMPARED
    m, stated = mass_kg(solid, recipe.material or ""), stated_mass_kg(doc.pages[0]) if doc.pages else None
    if m is not None:
        checks["mass_kg"] = round(m, 4)
    if stated:
        steel = m if m is not None else solid.Volume() * 7.85e-6
        what = "" if m is not None else " if it is steel"
        reason += f" Weight: model {steel:.4g} kg{what}, drawing {stated:g} kg ({100 * (steel / stated - 1):+.1f}%)."
    elif solid.Volume() > 0:
        grams = 1000 * m if m is not None else solid.Volume() * 7.85e-3
        reason += f" Weight{'' if m is not None else ' if it is steel'}: {grams:.4g} g. Compare it with the sheet."
    res = ConversionResult(recipe=recipe, solid=solid, timings={}, checks=checks, dimension_use=[], section=None)
    name = " ".join(x for x in ((tb.drawing_number if tb else None), (tb.title if tb else None)) if x)
    res.product_name = name or Path(doc.source_path).stem
    res.verification = {"verdict": "NOT CHECKED", "reason": reason}
    if step_path:
        res.save_step(step_path, look)
    res.timings["total"] = time.perf_counter() - t0
    progress(100)
    return res
