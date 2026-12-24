"""The cut material of a section view taken from the picture itself: the areas between bold lines that are hatched.

Tracing a small view into lines loses short edges.  The areas keep them, because only the bold lines bound them.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from core.analysis.hatch_section import mirrored_pairs
from core.models.drawing import Page

log = logging.getLogger(__name__)


def picture_materials(page: Page) -> list[Polygon]:
    """Hatched areas in sheet mm, out to the middle of the bold lines around them"""
    if page._grey is None:
        return []
    gray, mm = page._grey
    dark = gray < 140
    deep = ndi.distance_transform_edt(dark).astype(np.float32)
    best: list[Polygon] = []
    for r in (1.5, 2.0, 2.5, 3.0, 4.0):
        if 2 * r * mm > 0.6:
            break
        pairs = mirrored_pairs(_areas(dark, deep, r, mm))
        if pairs and sum(p.area for p in pairs[0]) > 1.05 * sum(p.area for p in best):
            best = list(pairs[0])
    return best


def _areas(dark: np.ndarray, deep: np.ndarray, r: float, mm: float) -> list[Polygon]:
    # a round brush: it follows slanted strokes, where a square one breaks them
    n = int(np.ceil(r))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    bold = ndi.binary_dilation(deep >= r, np.hypot(x, y) <= r) & dark
    lab, count = ndi.label(~bold)
    if not count:
        return []
    size = np.bincount(lab.ravel())
    H, W = dark.shape
    out = []
    for i, (y, x) in enumerate(ndi.find_objects(lab), 1):
        h, w = y.stop - y.start, x.stop - x.start
        if size[i] * mm * mm < 4 or h > 0.5 * H or w > 0.5 * W or y.start == 0 or x.start == 0 or y.stop == H or x.stop == W:
            continue
        a = lab[y, x] == i
        if not _hatched(dark[y, x] & a, a):
            continue
        out.append(_polygon(a, _stroke(bold, a, y, x), mm, x.start, y.start))
    return [p for p in out if p is not None]


def _hatched(ink: np.ndarray, area: np.ndarray) -> bool:
    """Thin slanted lines, evenly over the area"""
    share = ink.sum() / area.sum()
    if not 0.03 < share < 0.6:
        return False
    g = ndi.gaussian_filter(ink.astype(float), 1.0)
    gy, gx = np.gradient(g)
    inner = ndi.binary_erosion(area, np.ones((3, 3)), iterations=3)
    m = np.hypot(gx, gy) * inner
    if m.sum() == 0:
        return False
    turn = np.degrees(np.arctan2(gy, gx)) % 180
    hist = np.bincount(np.minimum((turn / 5).astype(int), 35).ravel(), m.ravel(), 36)
    ring = hist + np.roll(hist, 1) + np.roll(hist, -1)
    top = int(ring.argmax())
    slanted = 15 <= (top * 5 + 2.5) % 90 <= 75
    lines, many = ndi.label(ink & inner, np.ones((3, 3)))
    return slanted and ring[top] > 0.5 * hist.sum() and many >= 3


def _stroke(bold, area, y, x) -> float:
    """Width of the bold lines around an area, in px"""
    big = np.zeros_like(bold[max(y.start - 25, 0) : y.stop + 25, max(x.start - 25, 0) : x.stop + 25])
    oy, ox = min(y.start, 25), min(x.start, 25)
    big[oy : oy + area.shape[0], ox : ox + area.shape[1]] = area
    wall = bold[max(y.start - 25, 0) : y.stop + 25, max(x.start - 25, 0) : x.stop + 25]
    runs = []
    for m, w in ((big, wall), (big.T, wall.T)):
        for r in range(0, len(m), 3):
            ends = np.flatnonzero(np.diff(m[r].astype(np.int8)) == -1) + 1
            for e in ends:
                stop = np.flatnonzero(~w[r, e:])
                if len(stop) and 0 < stop[0] < 25:
                    runs.append(stop[0])
    return float(np.median(runs)) if runs else 2.0


def _polygon(area: np.ndarray, stroke: float, mm: float, x0: int, y0: int) -> Polygon | None:
    area = ndi.binary_fill_holes(area)
    e = np.diff(np.pad(area.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    a, b = np.argwhere(e == 1), np.argwhere(e == -1)
    p = unary_union([box(s, r, t, r + 1) for (r, s), (_, t) in zip(a, b, strict=True)])
    if isinstance(p, MultiPolygon):
        p = max(p.geoms, key=lambda q: q.area)
    ring = _straightened(np.array(p.exterior.coords)[:-1], stroke)
    p = Polygon([((x + x0) * mm, (y + y0) * mm) for x, y in ring])
    return p if p.is_valid and p.area > 0 else None


def _straightened(ring: np.ndarray, stroke: float = 0.0, least: float = 6.0) -> np.ndarray:
    """Corners of the stepped pixel outline of an area, moved out to the middle of the line around it.
    Everything is measured on the pixels and moved afterwards: a line drawn half a width further out."""
    corners = np.array(Polygon(ring).simplify(1.0).exterior.coords)[:-1]
    at = [int(np.argmin(np.hypot(*(ring - c).T))) for c in corners]
    if np.median(np.diff(at)) < 0:
        ring, at = ring[::-1], [len(ring) - 1 - i for i in at]
    n = len(corners)
    x, y = ring.T
    turning = math.copysign(1.0, float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))

    def outward(d):
        return np.array([d[1], -d[0]]) / max(np.hypot(*d), 1e-9) * turning

    lines, normals = [], []  # (point, direction) of every side long enough to have one
    for i in range(n):
        a, b = corners[i], corners[(i + 1) % n]
        d, long = np.abs(b - a), float(np.hypot(*(b - a)))
        k = 0 if d[0] < d[1] else 1
        run = _run(ring, at[i], at[(i + 1) % n])
        normals.append(outward(b - a))
        if long >= least and d[k] <= min(1.6 if long < 15 else 2.2, 0.12 * long + 0.6):
            w = np.abs(np.diff(run[:, 1 - k]))
            mid = (run[1:, k] + run[:-1, k]) / 2
            order = np.argsort(mid)
            half = np.searchsorted(np.cumsum(w[order]), w.sum() / 2)
            p = a.copy()
            p[k] = mid[order][min(half, len(order) - 1)]
            lines.append((p, np.array([0.0, 1.0]) if k == 0 else np.array([1.0, 0.0])))
            normals[-1] = np.round(normals[-1])
        elif long >= least:
            mids = (run[1:] + run[:-1]) / 2
            c = mids.mean(0)
            u = np.linalg.svd(mids - c)[2][0]
            lines.append((c, u))
            normals[-1] = outward(u * math.copysign(1.0, u @ (b - a)))
        else:
            lines.append(None)
    for i in range(n):  # one side in two pieces, a speck between them
        for j in (i + 1, i + 2):
            a, b = lines[i], lines[j % n]
            if a is None or b is None or max(abs(a[1])) < 1.0 or abs(a[1] @ b[1]) < 1.0:
                continue
            k = 0 if a[1][0] == 0 else 1
            if normals[i] @ normals[j % n] > 0.5 and abs(a[0][k] - b[0][k]) < 1.1:
                size = [np.hypot(*(corners[(q + 1) % n] - corners[q % n])) for q in (i, j)]
                a[0][k] = b[0][k] = (a[0][k] * size[0] + b[0][k] * size[1]) / sum(size)
                break
    square = _square_corners(ring, at, corners, lines, normals, stroke)
    moved = [q and (q[0] + m * stroke / 2, q[1]) for q, m in zip(lines, normals, strict=True)]
    out = []
    for i in range(n):
        if i in square:
            out += square[i]
            continue
        before, after = moved[i - 1], moved[i]
        m = normals[i - 1] + normals[i]
        c = corners[i] + m / max(1 + float(normals[i - 1] @ normals[i]), 0.5) * stroke / 2
        if before is None or after is None:
            out.append(c if before is after else _foot(c, before or after))
            continue
        p = _meet(before, after)
        if p is not None and np.hypot(*(p - c)) < 4:
            out.append(p)
            continue
        a, b = _foot(c, before), _foot(c, after)
        out += [a, b] if np.hypot(*(a - b)) > 0.75 else [b]
    return np.array(out)


def _run(ring, i0: int, i1: int) -> np.ndarray:
    return ring[i0 : i1 + 1] if i1 > i0 else np.vstack([ring[i0:], ring[: i1 + 1]])


def _meet(a, b):
    cross = a[1][0] * b[1][1] - a[1][1] * b[1][0]
    if abs(cross) < 0.17:
        return None
    q = b[0] - a[0]
    return a[0] + a[1] * (q[0] * b[1][1] - q[1] * b[1][0]) / cross


def _square_corners(ring, at, corners, lines, normals, stroke: float) -> dict[int, list]:
    """Corners between a level and an upright side that are rounded or cut at 45°: which of the two fits the pixels
    better, and how large.  {index of a corner: the points that replace it}"""
    n = len(corners)
    level = [q is not None and max(abs(q[1])) == 1.0 for q in lines]
    out: dict[int, list] = {}
    for i in range(n):
        if not level[i]:
            continue
        j = i + 1
        while j < i + 7 and not level[j % n]:
            j += 1
        if not level[j % n] or j == i + 1 or abs(lines[i][1] @ lines[j % n][1]) > 0.5:
            continue
        x = _meet(lines[i], lines[j % n])
        u, v = lines[i][1], lines[j % n][1]
        back = u * math.copysign(1.0, u @ (corners[i] - x))
        on = v * math.copysign(1.0, v @ (corners[(j + 1) % n] - x))
        run = _run(ring, at[i], at[(j + 1) % n])
        mids = (run[1:] + run[:-1]) / 2 - x
        s, t = mids @ back, mids @ on  # distance along either side
        reach = max(np.hypot(*(corners[(i + 1) % n] - x)), np.hypot(*(corners[j % n] - x)))
        near = (np.maximum(s, t) < 1.6 * reach + 4) & (np.minimum(s, t) > -2)
        s, t = s[near], t[near]
        if reach > 45 or len(s) < 4:
            continue
        fits = []
        for r in np.arange(0.0, 2.2 * reach + 2, 0.25):
            inside = (s < r) & (t < r)
            sides = np.minimum(np.abs(s), np.abs(t))
            curve = np.where(inside, np.abs(np.hypot(r - s, r - t) - r), sides)
            cut = np.where(inside, np.abs(s + t - r) / np.sqrt(2), sides)
            fits += [(float(curve.mean()), "round", r), (float(cut.mean()), "cut", r)]
        miss, kind, r = min(fits)
        other = min(f[0] for f in fits if f[1] != kind)
        if miss > 0.7 or (r > 6 and miss > 0.9 * other):  # neither: it stays as it is
            continue
        convex = 1.0 if normals[i] @ back < 0.5 and normals[i] @ on < 0 else -1.0
        if kind == "cut":
            middle = np.minimum(s, t) > 1.5  # away from the lines that end in its corners
            r = float(np.median((s + t)[middle])) if middle.sum() > 3 else r
        # half a line width further out: a round grows by all of it, a cut by less, and inner corners shrink
        r += convex * stroke * (0.5 if kind == "round" else 1 - math.sqrt(0.5))
        x = x + (normals[i] + normals[j % n]) * stroke / 2
        if r < max(1.5, 0.75 * stroke):
            points = [x]
        elif kind == "round":
            turn = np.radians(np.arange(0, 91, 10))
            points = [x + back * r * (1 - np.sin(a)) + on * r * (1 - np.cos(a)) for a in turn]
        else:
            points = [x + back * r, x + on * r]
        for k in range(i + 1, j + 1):
            out[k % n] = []
        out[(i + 1) % n] = points
    return out


def _foot(p, line):
    return line[0] + line[1] * ((p - line[0]) @ line[1])
