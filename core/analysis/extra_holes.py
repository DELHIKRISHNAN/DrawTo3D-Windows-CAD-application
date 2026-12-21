"""Holes beside the axis and hexagon sockets, cut into a part whose outline was read from its section.

The round view gives size and place, the section gives the depth.  A hole goes in only when its depth is known:
drawn in the section, equal to that of the same hole elsewhere on the circle, or stated in words on the sheet.
"""

from __future__ import annotations

import logging
import math
import re

from shapely.geometry import LineString, Polygon

from core.models.recipe import Cut

log = logging.getLogger(__name__)
DEPTH = re.compile(r"HOLE\s+DEPTH\s+(\d+)\s*X\s*(\d+(?:[.,]\d+)?)", re.I)


def add_holes(sec, seen, page) -> list[Cut]:
    """Puts the holes into ``sec.part``; returns those of ``seen`` that are in the model now."""
    if seen is None or not seen.part.cuts or sec.part.bore is not None or not seen.runs:
        return []
    x0, x1, upright, k = seen.place
    box = sec.view_bbox
    lo, hi = (box[1], box[3]) if upright else (box[0], box[2])
    if abs(k / sec.scale - 1) > 0.01 or not (lo - 0.5 < x0 and x1 < hi + 0.5):
        return []  # another view or another scale
    ring = [q for s in sec.part.segments for q in ((s.start, s.mid) if s.mid else (s.start,))]
    body = Polygon(ring).buffer(0)
    z0, _, z1, _ = body.bounds
    length = z1 - z0
    ahead = (x0 - lo) / k  # a face at the end may have been passed over in the views
    if ahead > 0.05 * length + 0.35 or (x1 - lo) / k > length + 0.35:
        return []
    flip = upright  # up the sheet is the positive direction of an upright section
    wanted = [
        (c, run, side)
        for c, run, side in zip(seen.part.cuts, seen.runs, seen.seen_from, strict=True)
        if c.shape == "hexagon" or math.hypot(c.x, c.y) > 0.3
    ]
    done, cuts, said = [], [], []
    for c, run, side in wanted:
        r = math.hypot(c.x, c.y)
        same = [(q, n) for q, n, _ in wanted if q.shape == c.shape and q.size == c.size and abs(math.hypot(q.x, q.y) - r) < 0.15]
        why = "drawn in the section"
        run = (run[0] + ahead, run[1] + ahead) if run else None
        if run is None:
            run = next(((n[0] + ahead, n[1] + ahead) for _, n in same if n), None)
            why = "as the same hole in the section"
        if run is None:
            run = _in_words(page, body, r, side != "right" if not flip else side == "right", len(same))
            why = "as the sheet says in words"
        if run is None:
            continue
        a, b = run
        a, b = _to_the_face(body, r, z0, a, b)
        a, b = (0.0 if a < 0.35 else a), (length if b > length - 0.35 else b)
        if (
            c.depth and ahead < 0.35 and (x1 - x0) / k > length - 0.35 and why == "drawn in the section"
        ):  # rounded to the printed depth
            a, b = (a, a + c.depth) if c.end == "left" else (b - c.depth, b)
        start, end, y = a, b, c.y
        if flip:  # turned over about the X axis
            start, end, y = length - b, length - a, -c.y
        cut = Cut(shape=c.shape, size=c.size, x=c.x, y=y, start=round(start, 3), depth=round(end - start, 3))
        cuts.append(cut)
        done.append(c)
        name = f"Hexagon {c.size:g}" if c.shape == "hexagon" else f"Hole Ø{c.size:g}"
        said.append(f"{name}, {r:.2f} mm from the axis, {cut.depth:g} deep: measured in the views, depth {why}. Please check.")
    if not cuts:
        return []
    filled = _without_grooves(sec.part, cuts, z0)
    if not _fits(filled, cuts):
        return []
    sec.turned = sec.part.model_copy()
    sec.part.segments = filled.segments
    sec.part.cuts = cuts
    sec.part.notes[:0] = list(dict.fromkeys(said))
    return done


def _to_the_face(body, r: float, z0: float, a: float, b: float, reach: float = 0.7):
    """The mouth of a hole is chamfered or open in the outline: the hole starts at the face around it."""
    x0, x1 = body.bounds[0] - 1, body.bounds[2] + 1
    faces = []
    for d in (-3.0, -2.5, 2.5, 3.0):
        hit = body.intersection(LineString([(x0, r + d), (x1, r + d)]))
        for g in getattr(hit, "geoms", [hit]):
            if not g.is_empty:
                faces += [g.bounds[0] - z0, g.bounds[2] - z0]
    low = [f for f in faces if a - reach < f < a]
    high = [f for f in faces if b < f < b + reach]
    if low and not high:
        a = max(low)
    elif high and not low:
        b = min(high)
    return a, b


def _without_grooves(part, cuts, z0: float):
    """A blind hole drawn in the section looks like a ring groove in the outline: that part of the outline is closed."""
    segs = list(part.segments)
    for c in cuts:
        r = math.hypot(c.x, c.y)
        if c.shape != "round" or r < 0.3:
            continue
        a, b, half = z0 + c.start, z0 + c.start + c.depth, c.size / 2

        def inside(p, a=a, b=b, half=half, r=r):  # with the chamfer at its mouth and the tip of the drill
            return a - 0.7 < p[0] < b + half + 0.1 and abs(p[1] - r) < half + 0.4

        hit = [i for i, s in enumerate(segs) if inside(s.start) and inside(s.end)]
        n = len(segs)
        first = next((i for i in hit if (i - 1) % n not in hit), None)
        if first is None:
            continue
        run = [first]
        while (run[-1] + 1) % n in hit:
            run.append((run[-1] + 1) % n)
        p, q = segs[run[0]].start, segs[run[-1]].end
        if len(run) != len(hit) or len(run) < 3 or abs(p[0] - q[0]) > 0.2 or abs(p[1] - q[1]) < 0.8 * c.size:
            continue
        line = segs[run[0]].model_copy(update={"kind": "line", "mid": None, "end": q})
        segs = [line] + [segs[(run[-1] + 1 + j) % n] for j in range(n - len(run))]
    return part.model_copy(update={"segments": segs})


def _in_words(page, body, r: float, from_low: bool, count: int):
    """The interval of a hole whose depth stands in a note, starting at the face in which it is drawn"""
    for t in page.texts:
        m = DEPTH.search(t.text)
        if not m or int(m.group(1)) != count:
            continue
        z0, _, z1, _ = body.bounds
        hit = body.intersection(LineString([(z0 - 1, r), (z1 + 1, r)]))
        if hit.is_empty:
            return None
        a, _, b, _ = hit.bounds
        depth = float(m.group(2).replace(",", "."))
        if depth >= b - a:
            return None
        return (a - z0, a - z0 + depth) if from_low else (b - z0 - depth, b - z0)
    return None


def _fits(part, cuts) -> bool:
    """One valid body that has lost material at every hole?"""
    from core.builders.revolved import BuildError, build_revolved

    try:
        before = build_revolved(part).Volume()
        for c in cuts:
            if build_revolved(part.model_copy(update={"cuts": [c]})).Volume() > before - 0.01:
                return False
        build_revolved(part.model_copy(update={"cuts": cuts}))
    except (BuildError, ValueError, RuntimeError) as exc:
        log.debug("The holes were left out: %s", exc)
        return False
    return True
