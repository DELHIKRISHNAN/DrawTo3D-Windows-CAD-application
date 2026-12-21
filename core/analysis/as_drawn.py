"""The outline kept as it is drawn, with its straight sides moved to the solved sizes.

The usual way rebuilds an outline from its main sides and gives every corner a fillet or a chamfer.  Relief
grooves, thread ends and shallow slopes are none of these, and the rebuilt outline then differs from the drawing.
Here every drawn piece stays; only the real fillets and chamfers get their printed size.
"""

from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Polygon

from core.models.recipe import ProfileSegment


class Stretch:
    """Drawn position -> solved position: exact on the known levels, in proportion between them."""

    def __init__(self, drawn, solved, fixed=None) -> None:
        pairs = sorted(zip(map(float, drawn), map(float, solved), strict=True))
        if fixed is not None and all(abs(a - fixed) > 0.02 for a, _ in pairs):
            pairs = sorted([*pairs, (fixed, fixed)])
        keep: list[tuple[float, float]] = []
        for a, b in pairs:  # sizes that swap places would fold the outline
            if not keep or (a > keep[-1][0] + 1e-9 and b > keep[-1][1] + 1e-9):
                keep.append((a, b))
        self.a, self.b = np.array(keep).T

    def __call__(self, v: float) -> float:
        i = int(np.argmin(abs(self.a - v)))
        if abs(self.a[i] - v) < 0.02 or v < self.a[0] or v > self.a[-1]:
            at = self.b[i] + (0.0 if abs(self.a[i] - v) < 0.02 else v - self.a[i])
            return float(at)
        return float(np.interp(v, self.a, self.b))


def outline_of(prims, fz: Stretch, fr: Stretch, corners: dict[int, object]) -> list[ProfileSegment]:
    """``prims``: the drawn pieces ("line", a, b) / ("arc", points); ``corners``: index -> Corner with its size."""

    def move(p):
        return np.array([fz(p[0]), max(fr(p[1]), 0.0)])

    n = len(prims)
    ends = [(move(p[1]), move(p[2])) if p[0] == "line" else (move(p[1][0]), move(p[1][-1])) for p in prims]
    cut: dict[int, tuple] = {}  # a corner rebuilt at its printed size: (start, end, middle or None)
    for i, t in corners.items():
        a, b = (i - 1) % n, (i + 1) % n
        if n < 4 or prims[a][0] != "line" or prims[b][0] != "line" or a in corners or b in corners:
            continue
        got = _corner(ends[a], ends[b], t)
        if got and max(math.dist(got[0], ends[i][0]), math.dist(got[1], ends[i][1])) < 0.08 + 1.5 * abs(t.size - t.measured):
            cut[i] = got
    out: list[ProfileSegment] = []
    for i, p in enumerate(prims):
        a, b = ends[i]
        if i in cut:
            a, b, mid = cut[i]
            kind = {"kind": "line", "face": "cone", "note": "chamfer"}
            if mid is not None:
                kind = {"kind": "arc", "mid": _t(mid), "radius": float(corners[i].size), "face": "torus", "note": "fillet"}
            out.append(ProfileSegment(start=_t(a), end=_t(b), **kind))
            continue
        if p[0] == "line":
            before, after = (i - 1) % n, (i + 1) % n
            a = cut[before][1] if before in cut else a
            b = cut[after][0] if after in cut else b
            out.append(ProfileSegment(kind="line", start=_t(a), end=_t(b), face=_face(a, b)))
            continue
        pts = [move(q) for q in p[1]]
        c, r = _circle(np.array(pts))
        mid = c + (pts[len(pts) // 2] - c) / max(np.linalg.norm(pts[len(pts) // 2] - c), 1e-12) * r
        round_ = max(abs(math.dist(q, c) - r) for q in pts) < 0.02 and _bulge(pts) > 0.004 and r < 500
        if round_:
            out.append(
                ProfileSegment(kind="arc", start=_t(a), end=_t(b), mid=_t(mid), center=_t(c), radius=float(r), face="torus")
            )
        else:
            out += [
                ProfileSegment(kind="line", start=_t(q), end=_t(w), face=_face(q, w))
                for q, w in zip(pts[:-1], pts[1:], strict=True)
            ]
    out = [s for s in out if math.dist(s.start, s.end) > 0.01]  # joints of the drawn lines
    return [s.model_copy(update={"end": out[(k + 1) % len(out)].start}) for k, s in enumerate(out)]


def misses(segments: list[ProfileSegment], drawn: Polygon, fz: Stretch, fr: Stretch) -> float:
    """Largest distance between a built outline and the drawn one at the solved sizes; inf when it crosses itself."""
    ring = [q for s in segments for q in ((s.start, s.mid) if s.mid else (s.start,))]
    if len(ring) < 3 or not Polygon(ring).is_valid:
        return math.inf
    want = LineString([(fz(z), max(fr(r), 0.0)) for z, r in drawn.exterior.coords])
    return float(want.hausdorff_distance(LineString([*ring, ring[0]])))


def _corner(before, after, t):
    """A fillet or chamfer of the size of ``t`` between two sides, or None when they do not meet in a corner."""
    (p0, p1), (q0, q1) = before, after
    u, v = p1 - p0, q1 - q0
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    if min(lu, lv) < 1e-6 or abs(u[0] * v[1] - u[1] * v[0]) < 0.05 * lu * lv:
        return None
    s, _ = np.linalg.solve(np.array([u, -v]).T, q0 - p0)
    tip, a, b = p0 + s * u, -u / lu, v / lv
    if t.kind == "chamfer":
        return tip + a * t.size, tip + b * t.size, None
    half = math.acos(max(-1.0, min(1.0, float(a @ b)))) / 2
    way = (a + b) / max(np.linalg.norm(a + b), 1e-12)
    c = tip + way * t.size / math.sin(half)
    return tip + a * t.size / math.tan(half), tip + b * t.size / math.tan(half), c - way * t.size


def _circle(pts: np.ndarray):
    mid = pts.mean(axis=0)
    q = pts - mid
    sol, *_ = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q**2).sum(1), rcond=None)
    return sol[:2] + mid, float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0.0)))


def _bulge(pts) -> float:
    a, b = np.array(pts[0]), np.array(pts[-1])
    n = max(np.linalg.norm(b - a), 1e-12)
    return max(abs((b - a)[0] * (q - a)[1] - (b - a)[1] * (q - a)[0]) / n for q in np.array(pts))


def _face(a, b) -> str:
    return "cylinder" if abs(a[1] - b[1]) < 1e-9 else "plane" if abs(a[0] - b[0]) < 1e-9 else "cone"


def _t(p) -> tuple[float, float]:
    return (round(float(p[0]), 9), round(float(p[1]), 9))
