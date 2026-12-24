"""Plates, blocks and discs drawn as a plan view with a front and a side view, without a section.

The part is cut into layers at every height at which a horizontal edge is drawn.  In each layer those outlines of the
plan view are chosen whose edges, and only whose edges, are drawn in the front and side views.  An outline inside
another one is a hole, an outline inside a hole is material again, and a strip across the part is a slot.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from core.analysis.view_ink import Ink, Loop, View

log = logging.getLogger(__name__)
EMPTY = Polygon()


@dataclass
class Wall:
    """The side of one outline through one layer: upright, or leaning from ``low`` to ``high``"""

    low: int  # number of the outline at the bottom of the layer
    high: int
    shape: str = "straight"  # straight | line | round_in | round_out
    z0: float = 0.0  # where a leaning wall starts and ends; it may pass through several layers
    z1: float = 0.0
    size: float = 0.0  # radius of a round edge; the arc runs on beyond upright when the span is higher than that

    @property
    def key(self):
        return (self.low, self.high, self.shape, self.z0, self.z1)

    def share(self, t: float) -> float:
        """How far the wall has moved from ``low`` to ``high`` at the relative height t"""
        if self.shape == "line":
            return t
        h = (self.z1 - self.z0) / self.size if self.size else 1.0
        if self.shape == "round_in":  # flat at the top
            return 1 - math.sqrt(max(1 - (1 - (1 - t) * h) ** 2, 0.0))
        return math.sqrt(max(1 - (1 - t * h) ** 2, 0.0))  # round_out: flat at the bottom


@dataclass
class Layer:
    z0: float  # px over the bottom
    z1: float
    walls: list[Wall] = field(default_factory=list)
    miss: float = 0.0


@dataclass
class Reading:
    loops: list[Loop]
    layers: list[Layer]
    plan: View
    front: View
    side: View | None
    turn: int
    rows: tuple = ()  # the front and the side view, row by row
    base: float = 0.0  # px of the bottom edge over the lowest row
    top: float = 0.0


# --- outlines as areas ---------------------------------------------------------------------------------------------


def area_of(q: Loop) -> Polygon:
    if q.kind == "circle":
        return _disc(q.center, q.radius)
    if q.kind == "part":
        n = np.array(q.normal)
        d = np.array([-n[1], n[0]])
        far = 4 * q.radius
        at = n * q.offset + d * (d @ np.array(q.center))
        half = Polygon([at - d * far, at + d * far, at + d * far + n * far, at - d * far + n * far])
        return _disc(q.center, q.radius).intersection(half)
    return Polygon(q.points)


def _disc(c, r) -> Polygon:
    t = np.arange(180) * 2 * np.pi / 180
    return Polygon(np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)])


def between(a: Loop, b: Loop, u: float) -> Loop:
    """The outline on the way from a to b"""
    if a is b or u <= 0:
        return a
    if u >= 1:
        return b
    mix = lambda p, q: p + (q - p) * u  # noqa: E731
    return Loop(
        a.kind,
        points=mix(a.points, _matched(a, b)) if len(a.points) else a.points,
        center=(mix(a.center[0], b.center[0]), mix(a.center[1], b.center[1])),
        radius=mix(a.radius, b.radius),
        normal=a.normal,
        offset=mix(a.offset, b.offset) if a.kind == "part" else a.offset,
        regular=a.regular,
    )


def _matched(a: Loop, b: Loop) -> np.ndarray:
    """Corners of b in the order of those of a"""
    p, q = a.points, b.points
    best = None
    for turned in (q, q[::-1]):
        for k in range(len(q)):
            r = np.roll(turned, k, axis=0)
            d = float(np.hypot(*(p - r).T).sum())
            if best is None or d < best[0]:
                best = (d, r)
    return best[1]


def offset_of(a: Loop, b: Loop) -> float | None:
    """Distance of two outlines that run along each other everywhere (+ when b is larger), or None"""
    if a.kind != b.kind:
        return None
    if a.kind == "circle":
        return b.radius - a.radius if math.dist(a.center, b.center) < 2 else None
    if a.kind == "part":
        if math.dist(a.center, b.center) > 2 or np.dot(a.normal, b.normal) < 0.999:
            return None
        return b.radius - a.radius if abs((a.offset - b.offset) - (b.radius - a.radius)) < 2 else None
    if a.kind == "strip":
        na, nb = _strip(a), _strip(b)
        if abs(na[0] @ nb[0]) < 0.9998:
            return None
        s = np.sign(na[0] @ nb[0])
        lo, hi = sorted((nb[1] * s, nb[2] * s))
        d0, d1 = na[1] - lo, hi - na[2]
        return (d0 + d1) / 2 if abs(d0 - d1) < 2 and d0 * d1 > 0 else None
    if len(a.points) != len(b.points):
        return None
    p, q = a.points, _matched(a, b)
    d = []
    A = Polygon(p)
    for i in range(len(p)):
        e = p[(i + 1) % len(p)] - p[i]
        n = np.array([-e[1], e[0]]) / np.hypot(*e)
        g = q[(i + 1) % len(p)] - q[i]
        if np.hypot(*g) < 1 or abs(n @ g) > 0.02 * np.hypot(*g):
            return None
        d.append(float((q[i] - p[i]) @ n))
    sign = -1 if A.exterior.is_ccw else 1
    d = np.array(d) * sign
    return float(d.mean()) if np.ptp(d) < 2.5 else None


def _strip(a: Loop):
    p = a.points
    d = (p[1] - p[0]) / math.dist(p[0], p[1])
    n = np.array([-d[1], d[0]])
    lo, hi = sorted((float(p[0] @ n), float(p[2] @ n)))
    return n, lo, hi


def section(areas: list[tuple[str, Polygon]]) -> Polygon | MultiPolygon:
    """The material of a layer: outlines inside others are holes, strips are cut out last"""
    solid = [a for k, a in areas if k != "strip" and not a.is_empty]
    solid.sort(key=lambda a: -a.area)
    depth = []
    for i, a in enumerate(solid):
        depth.append(sum(1 for b in solid[:i] if _inside(a, b)))
    out = EMPTY
    for level in range(max(depth, default=-1) + 1):
        ring = unary_union([a for a, d in zip(solid, depth, strict=True) if d == level])
        out = out.difference(ring) if level % 2 else out.union(ring)
    cut = [a for k, a in areas if k == "strip"]
    return out.difference(unary_union(cut)) if cut and not out.is_empty else out


def _crossing(a: Loop, b: Loop) -> bool:
    if a.kind == "strip" or b.kind == "strip":
        return False
    d = math.dist(a.center, b.center)
    return abs(a.radius - b.radius) + 1 < d < a.radius + b.radius - 1


def _clash(a: Loop, b: Loop) -> bool:
    """Can these two outlines not stand in one layer?  Different widths of one slot, or areas that share a side"""
    if a.kind != b.kind or a.kind in ("circle", "part"):
        return False
    if a.kind == "strip":
        (n, lo, hi), (m, low, high) = _strip(a), _strip(b)
        s = np.sign(n @ m)
        return abs(n @ m) > 0.9998 and max(lo, min(low * s, high * s)) < min(hi, max(low * s, high * s))
    p, q = Polygon(a.points), Polygon(b.points)
    if not p.intersects(q) or p.intersection(q).area < 0.05 * min(p.area, q.area):
        return False
    return p.exterior.intersection(q.exterior.buffer(1.5)).length > 0.15 * min(p.length, q.length)


def _inside(a, b) -> bool:
    p, q = a.bounds, b.bounds
    slack = 0.05 * (p[2] - p[0] + p[3] - p[1]) + 1
    if p[0] < q[0] - slack or p[1] < q[1] - slack or p[2] > q[2] + slack or p[3] > q[3] + slack:
        return False
    return a.difference(b).area < 0.02 * a.area


def edges_of(shape, axis: int) -> np.ndarray:
    """Where the upright edges and the outermost lines of a section are seen from the side"""
    out = []
    for g in getattr(shape, "geoms", [shape]):
        if g.is_empty or g.geom_type != "Polygon":
            continue
        for ring in (g.exterior, *g.interiors):
            p = np.asarray(ring.coords)[:-1]
            if len(p) < 3:
                continue
            a, b = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
            keep = (np.hypot(*a.T) > 0.05) & (np.hypot(*b.T) > 0.05)
            turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
            corner = (turn > math.radians(6)) & keep
            u = p[:, axis]
            tip = (u - np.roll(u, 1)) * (np.roll(u, -1) - u) <= 0
            out.append(u[corner | tip])
    if not out:
        return np.empty(0)
    u = np.sort(np.concatenate(out))
    return u[np.append(True, np.diff(u) > 0.8)]


# --- the front and side view ----------------------------------------------------------------------------------------


@dataclass
class Rows:
    """Upright and leaning lines of one view, row by row, with their dashes joined"""

    seen: np.ndarray  # rows from the bottom up, columns
    bold: np.ndarray
    lines: list[tuple[np.ndarray, np.ndarray]]  # per row: positions, and whether each is a visible outline
    masked: np.ndarray  # covered by an arrow head: nothing can be said about a line there
    zero: float  # sheet position of column 0
    sign: int = 1
    base: float = 0.0  # plan position that belongs to ``sign`` * column

    def missing(self, have: np.ndarray, r: int, reach: float = 2.2) -> float:
        """How many of these columns have no line in row r"""
        r = min(r, len(self.lines) - 1)
        at = self.lines[r][0]
        lost = np.abs(have[:, None] - at[None, :]).min(1) > reach if len(at) else np.ones(len(have), bool)
        c = np.clip(np.round(have).astype(int), 0, self.masked.shape[1] - 1)
        return float((lost & ~self.masked[r, c]).sum())

    def column(self, u):
        """Column of a plan coordinate"""
        return (np.asarray(u) - self.base) * self.sign


def rows_of(k: Ink, v: View, base: float, sign: int) -> Rows:
    m = 6
    x0, x1, y0, y1 = int(round(v.x0)) - m, int(round(v.x1)) + m + 1, int(round(v.y0)), int(round(v.y1)) + 1
    a, b = k.ink[y0:y1, x0:x1], k.thick[y0:y1, x0:x1]
    # long level lines are heights, not walls
    flat = ndi.binary_opening(a, np.ones((1, 13)))
    a, b = a & ~flat, b & ~ndi.binary_opening(b, np.ones((1, 13)))
    joined = a.copy()
    for lean in (0, 3, -3, 6, -6, 9, -9):  # upright first: a leaning bridge must not join two lines side by side
        s = np.zeros((10, abs(lean) + 1), bool)
        for i in range(10):
            j = round(i * abs(lean) / 9)
            s[i, j if lean >= 0 else abs(lean) - j] = True
        more = ndi.binary_closing(np.pad(a, 12), s)[12:-12, 12:-12] & ~joined
        joined |= more if not lean else more & ~ndi.binary_dilation(joined, np.ones((1, 11)))
    seen, bold = joined[::-1], b[::-1]
    lines = []
    for r in range(len(seen)):
        e = np.diff(np.pad(seen[r].astype(np.int8), 1))
        i, j = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
        mid = (i + j - 1) / 2
        lines.append((mid, np.array([bold[r, p:q].any() for p, q in zip(i, j, strict=True)], bool)))
    under = ndi.binary_dilation(k.whole[y0:y1, x0:x1] & ~k.ink[y0:y1, x0:x1], np.ones((3, 5)))[::-1]
    return Rows(seen, bold, lines, under, x0, sign, base)


def levels_of(k: Ink, views: list[View]) -> list[float]:
    """Heights over the bottom at which level edges are drawn"""
    per_view: list[list[tuple[float, float]]] = []
    for v in views:
        found: list[tuple[float, float]] = []
        per_view.append(found)
        x0, x1 = int(round(v.x0)) - 1, int(round(v.x1)) + 2
        y0, y1 = max(int(round(v.y0)) - 6, 0), int(round(v.y1)) + 7  # the whole width of the outermost lines
        ink, bold = k.ink[y0:y1, x0:x1], k.thick[y0:y1, x0:x1]
        long = np.zeros(len(ink))
        for r in range(len(ink)):
            long[r] = max((b - a for a, b in _level_runs(ink, bold, r)), default=0)
        e = np.diff(np.pad((long > 0).astype(np.int8), 1))
        for i, j in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1), strict=True):
            w = np.where(long[i:j] > 0.6 * long[i:j].max(), 1.0, 0.0)
            grey = np.array([255.0 - k.gray[y0 + q, x0:x1][ink[q]].mean() if ink[q].any() else 0.0 for q in range(i, j)])
            w = w * grey  # the pale rows at the rim of a line weigh less
            found.append((v.y1 - (y0 + float((np.arange(i, j) * w).sum() / w.sum())), float(long[i:j].max())))
    found = sorted(q for one in _on_one_base(per_view) for q in one if -2.5 < q[0] < views[0].h + 2.5)
    out: list[list[tuple[float, float]]] = []
    for z in found:
        if out and z[0] - out[-1][-1][0] < 2.0:
            out[-1].append(z)
        else:
            out.append([z])
    zs = [float(np.average([z for z, _ in q], weights=[n for _, n in q])) for q in out]
    if zs and abs(zs[0]) < 2:  # a leader or datum mark on the bottom line pulls it off in one view
        zs[0] = min((z for z, _ in out[0]), key=abs)
    return zs


def _on_one_base(per_view: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """Heights of every view counted from the same bottom line: the frames of two views can lie a pixel apart.
    A view is moved only when its top then agrees too: a mark on the bottom line alone says nothing."""
    ends = []
    for one in per_view:
        low = [q for q in one if abs(q[0]) < 2.5]
        if not low:
            return per_view
        ends.append((max(low, key=lambda q: q[1])[0], max(z for z, _ in one)))
    bottom, top = min(ends, key=lambda q: abs(q[0]))
    out = []
    for one, (b, t) in zip(per_view, ends, strict=True):
        d = b - bottom
        better = abs(t - d - top) < min(abs(t - top), 0.75)
        out.append([(z - d, n) for z, n in one] if better else one)
    return out


def _level_runs(ink, bold, r) -> list[tuple[int, int]]:
    """Level lines in one row: bold ones, dashed ones, and short thin ones that do not climb"""
    row = np.pad(ink[r], 12)
    e = np.diff(np.pad(ndi.binary_closing(row, np.ones(9)).astype(np.int8), 1))
    out = []
    for a, b in zip(np.flatnonzero(e == 1) - 12, np.flatnonzero(e == -1) - 12, strict=True):
        n = b - a
        if n < 14 or ink[r, a:b].mean() < 0.62:
            continue
        if bold[r, a:b].mean() > 0.8:
            out.append((a, b))
        elif n >= 18 and not any(_climbs(ink, r, c) for c in (a - 1, b)):
            out.append((a, b))
    return out


def _climbs(ink, r, c) -> bool:
    """Does a line go on in the next row beyond its end, as one that leans a little does?"""
    if not 0 <= c < ink.shape[1] or not 0 < r < len(ink) - 1:
        return False
    return bool(ink[r - 1, c]) != bool(ink[r + 1, c])


# --- choosing the outlines of a layer ------------------------------------------------------------------------------------


class _Solver:
    def __init__(self, loops, front: Rows, side: Rows | None, levels: list[float]):
        self.levels = levels
        self.loops, self.views = loops, [(front, 0)] + ([(side, 1)] if side else [])
        self.clash = [{j for j in range(len(loops)) if i == j or _clash(a, loops[j])} for i, a in enumerate(loops)]
        self.pairs = []
        for i, a in enumerate(loops):
            for j, b in enumerate(loops):
                d = offset_of(a, b) if i != j else None
                if d is not None and 1.5 < abs(d) < 200:
                    self.pairs.append((i, j, d))

    def layer(self, z0: float, z1: float, before: set) -> Layer:
        if z1 - z0 < 9:  # the bold lines at both heights leave only the middle
            near = range(int(z0) + 2, max(int(math.ceil(z1)) - 1, int(z0) + 3))
            count = [sum(len(v.lines[min(q, len(v.lines) - 1)][0]) for v, _ in self.views) for q in near]
            mid = [abs(q - (z0 + z1) / 2) for q in near]
            order = np.argsort(0.7 * np.array(mid) - np.array(count), kind="stable")[:2]
            rows = np.array(sorted(near[int(i)] for i in order if count[i] > 0.7 * max(count) or i == order[0]))
        else:
            rows = np.unique(np.round(np.linspace(z0 + 3.5, z1 - 3.5, int(np.clip((z1 - z0) / 5, 2, 5)))).astype(int))
        self.rows, self.cache, self.height, self.span = rows, {}, z1 - z0, (z0, z1)
        spans = [(a, b) for a in self.levels for b in self.levels if a <= z0 and b >= z1]
        spans.sort(key=lambda q: q[1] - q[0])
        cands = [Wall(i, i) for i in range(len(self.loops))]
        for i, j, d in self.pairs:
            for a, b in spans:
                if abs(d) < 4 * (b - a):
                    cands.append(Wall(i, j, "line", a, b))
                if self.loops[i].kind != "strip" and abs(d) - 3 < b - a < 1.8 * abs(d):
                    size = abs(d) if b - a > abs(d) + 3 else b - a
                    rounds = [Wall(i, j, q, a, b, size) for q in ("round_in", "round_out")]
                    cands += [w for w in rounds if self._is_round(w)]
        # a leaning wall that starts further down has to be there in the layer below too
        cands = [w for w in cands if w.shape == "straight" or w.z0 > z0 - 1e-6 or w.key in before]
        self.slots: list[Wall] = []
        slots = [w for w in cands if self.loops[w.low].kind == "strip" and self._own(w) >= 0.85]
        cands = [w for w in cands if self.loops[w.low].kind != "strip"]
        best = self._solve(cands, before)
        for _ in range(3):  # a slot shortens every outline that it crosses, so each one is tried by itself
            tried = []
            held, first = self.slots, []
            for w in self._free(slots, self.slots):
                self.slots = [*held, w]
                cost = self._cost(self._quick(self._good(cands), before)) + self._habit(self.slots, before)
                first.append((cost, len(first), w))
            self.slots = held
            for _, _, w in sorted(first)[:3]:
                self.slots = [*held, w]
                cost, walls = self._solve(cands, before)
                tried.append((cost + self._habit(self.slots, before), walls, w))
                self.slots = held
            got = min(tried, key=lambda q: q[0], default=None)
            if got is None or got[0] > best[0] - 0.3:
                break
            best = got[:2]
            self.slots = [*self.slots, got[2]]
        walls = [*self._small_bevels(best[1], cands), *self.slots]
        return Layer(z0, z1, walls, self._cost([w for w in walls if self.loops[w.low].kind != "strip"]))

    def _small_bevels(self, walls: list[Wall], cands: list[Wall]) -> list[Wall]:
        """A small bevel leaves an upright side by too little for the search: it is one when the drawn line follows it
        clearly better, row by row, and the plan shows its other edge"""
        out = list(walls)
        for n, w in enumerate(walls):
            if w.shape != "straight" or self.height > 16:
                continue
            taken = {j for q in out if q is not w for i in (q.low, q.high) for j in self.clash[i]}
            ways = [
                v
                for v in cands
                if v.shape == "line" and w.low in (v.low, v.high) and self.height > v.z1 - v.z0 - 1e-6
                if not {v.low, v.high} & taken
            ]
            v = min(ways, key=self._off, default=None)
            if v is not None and self._off(v) < self._off(w) - 0.4:
                trial = [v if q is w else q for q in out]
                if self._cost(trial) < self._cost(out) + 0.3:
                    out[n] = v
        return out

    def _is_round(self, w: Wall) -> bool:
        """A round and a bevel differ by a pixel or two on a small edge, less than the search tells apart: there the
        round must lie nearer to the drawn line over all rows"""
        if w.z1 - w.z0 > 16 or abs(w.size - (w.z1 - w.z0)) > 1e-9:
            return True
        return self._off(w) < self._off(Wall(w.low, w.high, "line", w.z0, w.z1)) - 0.25

    def _off(self, w: Wall) -> float:
        """Mean distance in px of the outer edges of a leaning wall from the nearest drawn line"""
        out = []
        z0, z1 = self.span if w.shape == "straight" else (w.z0, w.z1)
        for r in range(int(z0) + 2, int(math.ceil(z1)) - 1):
            q = (
                self.loops[w.low]
                if w.low == w.high
                else between(self.loops[w.low], self.loops[w.high], w.share((r - z0) / (z1 - z0)))
            )
            b = area_of(q).bounds
            for v, axis in self.views:
                at = v.lines[min(r, len(v.lines) - 1)][0]
                out += [min(float(np.abs(at - float(v.column(u))).min()), 3.0) for u in (b[axis], b[axis + 2]) if len(at)]
        return float(np.mean(out)) if out else 0.0

    def _solve(self, cands: list[Wall], before) -> tuple[float, list[Wall]]:
        good = self._good(cands)
        round_ = [w for w in good if w.shape == "straight" and self.loops[w.low].kind != "polygon"]
        twins = [  # holes that run into each other hide a side of each other: they only fit together
            [u, v]
            for i, u in enumerate(round_)
            for v in round_[i + 1 :]
            if self._own(u) < 0.95 and self._own(v) < 0.95 and _crossing(self.loops[u.low], self.loops[v.low])
        ]
        chosen = self._quick(good, before)
        cost = self._cost(chosen) + self._habit(chosen, before)
        for _ in range(12):  # now with the true section: outlines may cover or cut one another
            best = None
            trials = [[q for q in chosen if q is not w] for w in chosen]
            for u, v in twins:
                if not any(q is u or q is v for q in chosen):
                    trials.append([*[q for q in chosen if q.low not in self.clash[u.low] | self.clash[v.low]], u, v])
            others = self._best_first(self._free(good, chosen), chosen, 8)
            trials += [[*chosen, w] for w in others]
            for w in chosen:
                rest = [q for q in chosen if q is not w]
                near = [v for v in self._free(good, rest) if v is not w and {v.low, v.high} & {w.low, w.high}]
                trials += [[*rest, v] for v in self._best_first(near, rest, 3)]
            for trial in trials:
                c = self._cost(trial) + self._habit(trial, before)
                if best is None or c < best[0] - 1e-9:
                    best = (c, trial)
            if best is None or best[0] >= cost - 1e-6:
                break
            cost, chosen = best
        return cost, chosen

    def _good(self, cands: list[Wall]) -> list[Wall]:
        """Outlines that agree with the views, one of each kind that explains the same lines"""
        key = ("good", self._tag())
        if key not in self.cache:
            out = {}
            for w in cands:
                if self._own(w) >= (0.85 if w.shape == "line" else 0.7):
                    on, lost = self._marks(w)
                    out.setdefault((w.low, w.shape == "straight", on.tobytes(), lost), w)
            self.cache[key] = list(out.values())
        return self.cache[key]

    def _marks(self, w: Wall) -> tuple[np.ndarray, float]:
        """(which drawn lines this outline explains, how many of its own edges are not drawn), over all rows and views"""
        key = ("marks", w.key, self._tag())
        if key not in self.cache:
            on, lost = [], 0.0
            for i, r in enumerate(self.rows):
                a = self._area(w, i)
                for v, axis in self.views:
                    have, (at, _) = v.column(edges_of(a, axis)), v.lines[min(r, len(v.lines) - 1)]
                    if self.loops[w.low].kind == "strip":
                        have = have[(have > 0) & (have < v.seen.shape[1])]
                    gap = np.abs(have[:, None] - at[None, :])
                    on.append(gap.min(0) < 2.6 if len(have) else np.zeros(len(at), bool))
                    lost += v.missing(have, r)
            self.cache[key] = (np.concatenate(on), lost)
        return self.cache[key]

    def _worth(self) -> np.ndarray:
        if "worth" not in self.cache:
            rows = [v.lines[min(r, len(v.lines) - 1)][1] for r in self.rows for v, _ in self.views]
            self.cache["worth"] = np.where(np.concatenate(rows), 1.0, 0.6)
        return self.cache["worth"]

    def _free(self, good: list[Wall], chosen: list[Wall]) -> list[Wall]:
        """Walls of outlines that are not in use yet: in one layer an outline has one wall"""
        used = {j for q in chosen for i in (q.low, q.high) for j in self.clash[i]}
        return [w for w in good if w.low not in used and w.high not in used]

    def _gains(self, walls: list[Wall], chosen: list[Wall]) -> np.ndarray:
        left = self._worth().copy()
        for q in chosen:
            left[self._marks(q)[0]] = 0
        return np.array([left[self._marks(w)[0]].sum() - self._marks(w)[1] for w in walls])

    def _best_first(self, walls: list[Wall], chosen: list[Wall], most: int) -> list[Wall]:
        if not walls:
            return []
        return [walls[i] for i in np.argsort(-self._gains(walls, chosen), kind="stable")[:most]]

    def _quick(self, good: list[Wall], before) -> list[Wall]:
        chosen: list[Wall] = []
        habit = {id(w): self._habit([w], before) for w in good}
        while True:
            left = self._free(good, chosen)
            if not left:
                return chosen
            g = self._gains(left, chosen) / len(self.rows) - np.array([habit[id(w)] for w in left])
            i = int(g.argmax())
            if g[i] <= 1e-6:
                return chosen
            chosen.append(left[i])

    def _habit(self, walls, before) -> float:
        """Between equals: outlines that go on from the layer below, upright walls; and an outline that agrees with
        both views is taken, also when another one in front of it already explains the same lines."""
        return sum(
            {"straight": 0.0, "line": 0.1}.get(w.shape, 0.13)
            + (1.0 if w.shape != "straight" and self.loops[w.low].kind == "strip" else 0)
            + (0.4 if w.shape != "straight" and w.z1 - w.z0 > self.height + 1 else 0)
            - (0.006 if w.key in before else 0)
            - (0.02 if self._own(w) > 0.95 else -0.02)
            for w in walls
        )

    def _area(self, w: Wall, i: int) -> Polygon:
        key = (*w.key, i)
        if key not in self.cache:
            t = (self.rows[i] - w.z0) / (w.z1 - w.z0) if w.z1 > w.z0 else 0.0
            self.cache[key] = area_of(between(self.loops[w.low], self.loops[w.high], w.share(t)))
        area = self.cache[key]
        if not self.slots or self.loops[w.low].kind == "strip":
            return area
        key = (*key, *(q.key for q in self.slots))
        if key not in self.cache:
            for q in self.slots:
                area = area.difference(self._area(q, i))
            self.cache[key] = area
        return self.cache[key]

    def _tag(self):
        return tuple(q.key for q in self.slots)

    def _own(self, w: Wall) -> float:
        """Share of the outermost lines of this outline that are drawn"""
        key = ("own", w.key, self._tag())
        if key not in self.cache:
            self.cache[key] = self._own_now(w)
        return self.cache[key]

    def _own_now(self, w: Wall) -> float:
        hit = []
        strip = self.loops[w.low].kind == "strip"
        for i, r in enumerate(self.rows):
            b = self._area(w, i).bounds
            if len(b) < 4 or b[0] != b[0]:  # nothing is left of it
                return 0.0
            for v, axis in self.views:
                n = v.seen.shape[1]
                for u in (b[axis], b[axis + 2]):
                    c = int(round(float(v.column(u))))
                    if strip and not 0 <= c < n:
                        continue
                    hit.append(0 <= c < n and r < len(v.seen) and v.seen[r, max(c - 2, 0) : c + 3].any())
        return float(np.mean(hit)) if hit else 0.0

    def _cost(self, walls) -> float:
        key = (frozenset(w.key for w in walls), self._tag())
        if key not in self.cache:
            total = 0.0
            for i in range(len(self.rows)):
                s = section([(self.loops[w.low].kind, self._area(w, i)) for w in [*walls, *self.slots]])
                for v, axis in self.views:
                    total += sum(compare_row(v, self.rows[i], s, axis)[:2])
            self.cache[key] = total / len(self.rows)
        return self.cache[key]


def compare_row(v: Rows, r: int, s, axis: int) -> tuple[float, float, int, int]:
    """(edges of the model that are not drawn, drawn lines that the model has not; how many of each there are)"""
    have = v.column(edges_of(s, axis))
    at, bold = v.lines[min(r, len(v.lines) - 1)]
    gap = np.abs(have[:, None] - at[None, :]) if len(have) and len(at) else np.zeros((len(have), len(at)))
    lost = v.missing(have, r)
    if len(at) and len(have):
        free = gap.min(0) > 2.6
    else:
        free = np.ones(len(at), bool)
    if gap.size:  # of two shapes with the same lines the one that lies closer
        near = gap.min(1)
        lost += 0.15 * float(np.clip(near[near <= 2.2] - 0.7, 0, None).sum())
    return lost, float(np.where(bold, 1.0, 0.6)[free].sum()), len(have), len(at)


def read_layers(k: Ink, loops: list[Loop], plan: View, front: View, side: View | None, turn: int) -> Reading:
    # columns are counted from the left edge of each view, less the margin that rows_of adds
    f = rows_of(k, front, plan.x0 - (front.x0 - (int(round(front.x0)) - 6)), 1)
    s = None
    if side is not None:
        margin = side.x0 - (int(round(side.x0)) - 6)
        s = rows_of(k, side, plan.y0 - margin, 1) if turn > 0 else rows_of(k, side, plan.y1 + margin, -1)
    views = [front] + ([side] if side else [])
    zs = levels_of(k, views)
    base = zs[0] if zs and abs(zs[0]) < 2 else 0.0
    top = zs[-1] if zs and abs(zs[-1] - front.h) < 3 else front.h
    zs = [0.0, *[z for z in zs if 2 < z < top - 2], top]
    solver = _Solver(loops, f, s, zs)
    layers, before = [], set()
    for a, b in zip(zs, zs[1:], strict=False):
        lay = solver.layer(a, b, before)
        before = {w.key for w in lay.walls}
        layers.append(lay)
    return Reading(loops, layers, plan, front, side, turn, (f, s), base, top)
