"""The three views of a plate or block, found in a picture of the sheet, with the outlines its plan view shows.

Everything here is measured in pixels of the picture; ``core.analysis.layers`` turns it into a part.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi


@dataclass
class View:
    """One view: its ink, and the centre lines of its outermost edges"""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0


@dataclass
class Ink:
    ink: np.ndarray  # everything drawn
    thick: np.ndarray  # visible outlines only
    stroke: float  # width of an outline
    whole: np.ndarray  # with the arrow heads, which cover pieces of the outline
    bold: np.ndarray
    gray: np.ndarray


@dataclass
class Loop:
    """A closed outline in the plan view: a circle or a polygon, or a strip between two parallel lines"""

    kind: str  # circle | polygon | strip | part (a circle on one side of a line)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # corners; for a strip: its two long sides
    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    normal: tuple[float, float] = (0.0, 0.0)  # part: the side that is kept, and where the line is
    offset: float = 0.0
    regular: int = 0  # corners of a regular polygon


def ink_of(gray: np.ndarray) -> Ink | None:
    """Outlines and thin lines of a sheet, or None when it has only one weight of line."""
    dark = gray < 140
    ink = gray < 240
    solid = ndi.binary_opening(dark, np.ones((2, 2)))
    whole, bold = ink.copy(), solid.copy()
    runs = _widths(solid)
    if not len(runs):
        return None
    stroke = float(np.median(runs))
    if stroke < 2 or stroke > 12:
        return None
    n = int(round(stroke)) + 3  # arrow heads and datum triangles are filled areas, not lines
    blobs = ndi.binary_opening(dark, np.ones((n, n)))
    if blobs.any():
        lab, count = ndi.label(ndi.binary_dilation(blobs, np.ones((3, 3)), iterations=2) & dark)
        solid &= lab == 0
        ink &= lab == 0
    return Ink(ink, solid, stroke, whole, bold, gray)


def _widths(m: np.ndarray) -> np.ndarray:
    rows = m[:: max(1, m.shape[0] // 300)]
    edge = np.diff(np.pad(rows.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    a, b = np.argwhere(edge == 1), np.argwhere(edge == -1)
    w = b[:, 1] - a[:, 1]
    return w[w < 20]


def views_of(k: Ink) -> list[View]:
    """Groups of connected outlines, without the frame of the sheet and its tables"""
    lab, _ = ndi.label(k.thick, np.ones((3, 3)))
    H, W = k.thick.shape
    boxes = []
    for s in ndi.find_objects(lab):
        y, x = s
        w, h = x.stop - x.start, y.stop - y.start
        if w > 0.7 * W or h > 0.7 * H or math.hypot(w, h) < 0.03 * W:
            continue
        boxes.append([x.start, y.start, x.stop, y.stop])
    joined = True
    while joined:
        joined = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] <= b[2] + 2 and b[0] <= a[2] + 2 and a[1] <= b[3] + 2 and b[1] <= a[3] + 2:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    joined = True
                    break
            if joined:
                break
    q = k.stroke / 2
    return [View(a + q - 0.5, b + q - 0.5, c - q - 0.5, d - q - 0.5) for a, b, c, d in boxes]


def arrange(views: list[View], tol: float = 3.0) -> tuple[View, View, View | None, int] | None:
    """(plan, front, side, direction): the plan stands over or under the front and is as wide; the side stands beside
    the front and is as high.  ``direction`` +1: the side view runs along the plan's y, -1: against it."""
    best = None
    for p in views:
        for f in views:
            if f is p or abs(p.x0 - f.x0) > tol or abs(p.x1 - f.x1) > tol or p.h < 1.2 * f.h:
                continue
            over = p.y1 < f.y0
            if not over and not p.y0 > f.y1:
                continue
            for s in views:
                if s in (p, f) or abs(s.y0 - f.y0) > tol or abs(s.y1 - f.y1) > tol or abs(s.w - p.h) > 2 * tol:
                    continue
                right = s.x0 > f.x1
                # third angle: the view from the right stands on the right, the front of the part at its left
                turn = -1 if right == over else 1
                if best is None or p.w * p.h > best[0].w * best[0].h:
                    best = (p, f, s, turn)
    return best


# --- outlines in the plan view ------------------------------------------------------------------------------------


def _drawn_share(on: np.ndarray, gap: int = 8) -> float:
    """Share of a closed row of samples that is drawn, solid or in dashes; lines that only cross it do not count"""
    n = len(on)
    if on.all():
        return 1.0
    if not on.any():
        return 0.0
    at = np.flatnonzero(on)
    holes = np.diff(np.append(at, at[0] + n))
    cut = np.flatnonzero(holes > gap + 1)
    if not len(cut):
        return 1.0
    at = np.concatenate([at[cut[0] + 1 :], at[: cut[0] + 1] + n])
    runs = np.split(at, np.flatnonzero(np.diff(at) > gap + 1) + 1)
    least = max(12.0, 0.07 * n)
    return sum(q[-1] - q[0] + 1 for q in runs if q[-1] - q[0] + 1 >= least and len(q) > 0.55 * (q[-1] - q[0] + 1)) / n


def _near(ink: np.ndarray, reach: int = 1) -> np.ndarray:
    return ndi.binary_dilation(ink, np.ones((3, 3)), iterations=reach)


def circles_in(ink: np.ndarray, box: View, least: float = 5.0) -> list[Loop]:
    """Circles, whole or partly drawn, dashed or not.  Centres come from chords: mid-points of ink pairs in a row
    and in a column vote for them."""
    x0, y0 = max(int(box.x0) - 4, 0), max(int(box.y0) - 4, 0)
    a = ink[y0 : int(box.y1) + 5, x0 : int(box.x1) + 5]
    out: list[Loop] = []
    H, W = a.shape
    dist_ok = _normals(a)
    for cy, cx in _centres(a):
        yy, xx = np.nonzero(a)
        r = np.hypot(xx - cx, yy - cy)
        most = min(max(cx, W - cx), max(cy, H - cy)) + 4
        hist = np.bincount(np.round(r * 2).astype(int), minlength=int(2 * most) + 4).astype(float)
        smooth = np.convolve(hist, [0.5, 1, 1, 1, 0.5], "same")
        radii = np.arange(len(smooth)) / 2
        full = smooth / np.maximum(2 * np.pi * radii, 1)
        for i in range(int(2 * least), len(full) - 1):
            if full[i] < 0.3 or full[i] < full[i - 1] or full[i] < full[i + 1] or radii[i] > most:
                continue
            got = _fit_circle(a, dist_ok, cx, cy, radii[i])
            if not got:
                continue
            mid, r = (got[0] + x0, got[1] + y0), got[2]
            if not any(math.dist(mid, c.center) < 1.5 and abs(r - c.radius) < 1.8 for c in out):
                out.append(Loop("circle", center=mid, radius=r))
    return out


def _centres(a: np.ndarray) -> list[tuple[float, float]]:
    """Places where the normals of many short pieces of line meet"""
    g = ndi.gaussian_filter(a.astype(float), 1.2)
    gy, gx = np.gradient(g)
    yy, xx = np.nonzero((np.hypot(gx, gy) > 0.06) & _near(a))
    d = np.hypot(gx[yy, xx], gy[yy, xx])
    ux, uy = gx[yy, xx] / d, gy[yy, xx] / d
    skew = (np.abs(ux) > 0.06) & (np.abs(uy) > 0.06)  # straight edges along the sheet have no centre
    yy, xx, ux, uy = yy[skew], xx[skew], ux[skew], uy[skew]
    H, W = a.shape
    votes = np.zeros((H, W))
    for r in np.arange(5, max(H, W) / 2 + 6, 1.0):
        for s in (1, -1):
            px, py = np.round(xx + s * r * ux).astype(int), np.round(yy + s * r * uy).astype(int)
            ok = (px >= 0) & (py >= 0) & (px < W) & (py < H)
            np.add.at(votes, (py[ok], px[ok]), 1.0)
    votes = ndi.gaussian_filter(votes, 1.5)
    top = (votes == ndi.maximum_filter(votes, 7)) & (votes > max(3.0, 0.02 * votes.max()))
    at = np.argwhere(top)
    order = np.argsort(-votes[top])[:60]
    return [(float(y), float(x)) for y, x in at[order]]


def _fit_circle(a, near, cx, cy, r) -> tuple[float, float, float] | None:
    for _ in range(4):
        n = max(int(2 * np.pi * r), 24)
        t = np.arange(n) * 2 * np.pi / n
        best = np.full(n, np.nan)
        for d in (0, 0.7, -0.7, 1.4, -1.4, 2.1, -2.1):
            x, y = np.round(cx + (r + d) * np.cos(t)).astype(int), np.round(cy + (r + d) * np.sin(t)).astype(int)
            ok = (x >= 0) & (y >= 0) & (x < a.shape[1]) & (y < a.shape[0])
            hit = np.zeros(n, bool)
            hit[ok] = a[y[ok], x[ok]]
            best = np.where(np.isnan(best) & hit, r + d, best)
        ok = ~np.isnan(best)
        if ok.sum() < 0.25 * n:
            return None
        # middle of the stroke, not its first pixel: weigh all ink close to the circle
        yy, xx = np.nonzero(a[max(int(cy - r) - 4, 0) : int(cy + r) + 5, max(int(cx - r) - 4, 0) : int(cx + r) + 5])
        yy, xx = yy + max(int(cy - r) - 4, 0), xx + max(int(cx - r) - 4, 0)
        q = np.abs(np.hypot(xx - cx, yy - cy) - r) < 2.6
        xx, yy = xx[q].astype(float), yy[q].astype(float)
        if len(xx) < 8:
            return None
        A = np.c_[2 * xx, 2 * yy, np.ones(len(xx))]
        s, *_ = np.linalg.lstsq(A, xx**2 + yy**2, rcond=None)
        nx, ny, nr = s[0], s[1], math.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 0.0))
        if math.hypot(nx - cx, ny - cy) > 4 or abs(nr - r) > 3:
            return None
        cx, cy, r = nx, ny, nr
    share = _drawn_share(_on_circle(a, cx, cy, r, near))
    return (cx, cy, r) if share > 0.42 else None


def _normals(a) -> tuple[np.ndarray, np.ndarray]:
    """Direction across the stroke at every pixel (doubled angle, so that both sides agree)"""
    g = ndi.gaussian_filter(a.astype(float), 0.8)
    gy, gx = np.gradient(g)
    c, s = ndi.gaussian_filter(gx * gx - gy * gy, 1.6), ndi.gaussian_filter(2 * gx * gy, 1.6)
    size = np.hypot(c, s) + 1e-12
    return c / size, s / size


def _on_circle(a, cx, cy, r, across=None) -> np.ndarray:
    n = max(int(2 * np.pi * r), 24)
    t = np.arange(n) * 2 * np.pi / n
    hit = np.zeros(n, bool)
    for d in (-0.8, 0, 0.8):
        x, y = np.round(cx + (r + d) * np.cos(t)).astype(int), np.round(cy + (r + d) * np.sin(t)).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < a.shape[1]) & (y < a.shape[0])
        on = a[y[ok], x[ok]]
        if across is not None:  # a line that only crosses the circle is not part of it
            on = on & (across[0][y[ok], x[ok]] * np.cos(2 * t[ok]) + across[1][y[ok], x[ok]] * np.sin(2 * t[ok]) > 0.72)
        hit[ok] |= on
    return hit


def lines_in(ink: np.ndarray, box: View, circles: list[Loop], least: float = 14.0, gap: float = 13.0) -> np.ndarray:
    """Straight lines (x0, y0, x1, y1), dashes joined"""
    x0, y0 = max(int(box.x0) - 2, 0), max(int(box.y0) - 2, 0)
    a = ink[y0 : int(box.y1) + 3, x0 : int(box.x1) + 3].copy()
    yy, xx = np.nonzero(a)
    keep = np.ones(len(xx), bool)
    for c in circles:
        keep &= np.abs(np.hypot(xx + x0 - c.center[0], yy + y0 - c.center[1]) - c.radius) > 3.0
    xx, yy = xx[keep].astype(float), yy[keep].astype(float)
    angles = np.deg2rad(np.arange(0, 180, 0.5))
    ca, sa = np.cos(angles), np.sin(angles)
    span = int(math.hypot(*a.shape)) + 3
    votes = np.zeros((len(angles), 2 * span))
    for i in range(len(angles)):
        rho = np.round(xx * ca[i] + yy * sa[i]).astype(int) + span
        votes[i] = np.bincount(rho, minlength=2 * span)
    out = []
    alive = np.ones(len(xx), bool)
    for _ in range(400):
        i, j = np.unravel_index(int(votes.argmax()), votes.shape)
        if votes[i, j] < 0.6 * least:
            break
        c, s, rho = ca[i], sa[i], j - span
        on = alive & (np.abs(xx * c + yy * s - rho) < 2.2)
        t = -xx[on] * s + yy[on] * c
        order = np.argsort(t)
        t, ids = t[order], np.flatnonzero(on)[order]
        found = False
        if len(t):
            for part in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > gap) + 1):
                length = t[part[-1]] - t[part[0]]
                if length < least or len(np.unique(np.round(t[part]))) < 0.5 * length:
                    continue
                mine = ids[part]
                for _turn in range(3):  # the first line may lean inside a wide stroke
                    px, py = xx[mine], yy[mine]
                    m = np.array([px.mean(), py.mean()])
                    _, _, vt = np.linalg.svd(np.c_[px, py] - m, full_matrices=False)
                    d, side = vt[0], vt[1]
                    u = (np.c_[px, py] - m) @ d
                    all_u = np.c_[xx - m[0], yy - m[1]] @ d
                    off = np.abs(np.c_[xx - m[0], yy - m[1]] @ side)
                    mine = np.flatnonzero(alive & (off < 1.9) & (all_u > u.min() - 1) & (all_u < u.max() + 1))
                out.append([*(m + d * u.min() + (x0, y0)), *(m + d * u.max() + (x0, y0))])
                gone = np.flatnonzero(alive & (off < 2.6) & (all_u > u.min() - 1) & (all_u < u.max() + 1))
                _forget(votes, xx[gone], yy[gone], ca, sa, span)
                alive[gone] = False
                found = True
        if not found:
            votes[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2] = 0
    return np.array(out).reshape(-1, 4)


def _forget(votes, x, y, ca, sa, span) -> None:
    for i in range(len(ca)):
        rho = np.round(x * ca[i] + y * sa[i]).astype(int) + span
        np.subtract.at(votes[i], rho, 1)


def polygons_in(lines: np.ndarray, reach: float = 13.0, most: int = 8) -> list[Loop]:
    """Closed chains of lines that meet at their ends"""
    n = len(lines)
    ends: dict[tuple[int, int], list[tuple[int, int, np.ndarray]]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            p = _cross(lines[i], lines[j])
            if p is None:
                continue
            for e in (0, 1):
                for f in (0, 1):
                    if math.dist(p, lines[i][2 * e : 2 * e + 2]) < reach and math.dist(p, lines[j][2 * f : 2 * f + 2]) < reach:
                        ends.setdefault((i, e), []).append((j, f, p))
                        ends.setdefault((j, f), []).append((i, e, p))
    out: list[Loop] = []
    seen = set()

    def walk(start, i, e, path, corners):
        for j, f, p in ends.get((i, e), ()):
            if j == start and len(path) > 2 and f == 0:
                key = frozenset(path)
                if key not in seen:
                    seen.add(key)
                    out.append(Loop("polygon", points=np.array([*corners, p])))
            elif j > start and j not in path and len(path) < most:
                walk(start, j, 1 - f, [*path, j], [*corners, p])

    for i in range(n):
        walk(i, i, 1, [i], [])
    out = [q for q in out if _area(q.points) > 30 and _simple(q.points)]
    out.sort(key=lambda q: len(q.points))
    kept: list[Loop] = []
    for q in out:  # two chains round the same area are one outline
        if not any(_same(q.points, k.points) for k in kept):
            kept.append(q)
    return kept


def _same(a, b) -> bool:
    from shapely.geometry import Polygon

    p, q = Polygon(a), Polygon(b)
    return p.symmetric_difference(q).area < 1.6 * min(p.length, q.length)


def drawn(ink: np.ndarray, p, q, gap: int = 9) -> float:
    """Share of the way from p to q that is drawn, solid or dashed"""
    on = _along(ink, p, q)
    if on is None:
        return 0.0
    at = np.flatnonzero(on)
    if not len(at):
        return 0.0
    holes = np.diff(np.concatenate([[-1], at, [len(on)]])) - 1
    return 1.0 - holes[holes > gap].sum() / len(on)


def _along(ink, p, q) -> np.ndarray | None:
    p, q = np.asarray(p, float), np.asarray(q, float)
    size = math.dist(p, q)
    if size < 3:
        return None
    n = int(size) + 1
    t = np.linspace(0, 1, n)[:, None]
    m = p + t * (q - p)
    across = np.array([-(q - p)[1], (q - p)[0]]) / size
    on = np.zeros(n, bool)
    for d in (-1.0, 0.0, 1.0):
        x, y = np.round(m[:, 0] + d * across[0]).astype(int), np.round(m[:, 1] + d * across[1]).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < ink.shape[1]) & (y < ink.shape[0])
        on[ok] |= ink[y[ok], x[ok]]
    return on


def _plain(k: Ink, p, q) -> np.ndarray:
    """Where the way from p to q runs along a thin line without dashes: a centre line, a dimension, a leader"""
    on, bold = _along(k.whole, p, q), _along(k.bold, p, q)
    return thin_runs(on, bold)


def thin_runs(on: np.ndarray, bold: np.ndarray, dash: int = 13) -> np.ndarray:
    thin = on & ~bold
    e = np.diff(np.pad(thin.astype(np.int8), 1))
    out = np.zeros(len(on), bool)
    for i, j in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1), strict=True):
        if j - i > dash:
            out[i:j] = True
    return out


def _centred(gray: np.ndarray, q: np.ndarray, reach: float = 3.5) -> np.ndarray:
    """A line moved to the middle of its stroke, as its shades of grey show it, where nothing else is beside it"""
    size = math.dist(q[:2], q[2:])
    d = (q[2:] - q[:2]) / size
    side = np.array([-d[1], d[0]])
    off = np.arange(-reach, reach + 0.1, 0.5)
    t = np.linspace(3, size - 3, max(int(size / 2), 8))
    at = q[:2] + t[:, None, None] * d + off[None, :, None] * side
    dark = 255.0 - ndi.map_coordinates(gray.astype(float), [at[..., 1], at[..., 0]], order=1, mode="nearest")
    peak = dark.max(1)
    clear = (peak > 60) & (dark[:, 0] < 0.3 * peak) & (dark[:, -1] < 0.3 * peak)
    if clear.sum() < max(6, 0.25 * len(t)):
        return q
    dark = dark[clear]
    move = float(np.median((dark * off).sum(1) / dark.sum(1)))
    return q + np.tile(side * move, 2) if abs(move) < 1.6 else q


def _trimmed(k: Ink, q: np.ndarray) -> np.ndarray | None:
    """A line without the extension and dimension lines that carry it on beyond the corners"""
    plain = _plain(k, q[:2], q[2:])
    good = np.flatnonzero(~plain)
    if len(good) < 12 or plain[good[0] : good[-1] + 1].mean() > 0.5:
        return None
    a, b = good[0] / (len(plain) - 1), good[-1] / (len(plain) - 1)
    d = q[2:] - q[:2]
    return np.array([*(q[:2] + a * d), *(q[:2] + b * d)])


def _is_edge(k: Ink, p, q) -> bool:
    return _edge(k, p, q) == 2


def _edge(k: Ink, p, q) -> int:
    """2: an edge of the part, bold or dashed; 1: a thin solid line, most often a centre line or dimension; 0: nothing"""
    on = _along(k.whole, p, q)
    if on is None or not on[:5].any() or not on[-5:].any() or drawn(k.whole, p, q, 12) < 0.96:
        return 0
    # a short hidden edge may be a single dash; two hidden edges behind each other may fill each other's gaps
    return 2 if _plain(k, p, q).mean() < (0.2 if len(on) > 40 else 0.65) else 1


def _through(lines: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Different straight lines, as (unit normal, distance); a short line may stand for several directions"""
    out: list[tuple[np.ndarray, float]] = []
    longer: list[np.ndarray] = []
    for q in sorted(lines, key=lambda q: -math.dist(q[:2], q[2:])):
        d = (q[2:] - q[:2]) / math.dist(q[:2], q[2:])
        n = np.array([-d[1], d[0]])
        if n[0] < -1e-6 or (abs(n[0]) < 1e-6 and n[1] < 0):
            n = -n
        for axis in ((1.0, 0.0), (0.0, 1.0)):  # nearly along the sheet is along the sheet
            if abs(n @ axis) > 0.9996:
                n = np.array(axis) * np.sign(n @ axis)
        # a short line does not tell its direction well: it is taken square to a longer one
        short = math.dist(q[:2], q[2:]) < 40
        ways = []
        for g in (g for o in longer for g in (o, np.array([-o[1], o[0]]))):
            if abs(n @ g) > (0.995 if short else 0.99998) and not any(abs(g @ w) > 0.9999 for w in ways):
                ways.append(g * np.sign(n @ g))
        if not short:
            ways = ways[:1] or [n]
            if not any(abs(ways[0] @ o) > 0.99999 for o in longer):
                longer.append(ways[0])
        m = (q[:2] + q[2:]) / 2
        for w in ways or [n]:
            if not any(abs(abs(w @ o) - 1) < 2e-4 and abs(m @ o - c) < 1.6 for o, c in out):
                out.append((w, float(m @ w)))
    return out


def rectangles_in(k: Ink, lines: np.ndarray) -> list[Loop]:
    """Rectangles at any angle whose four sides are drawn; the sides may run on or be hidden in part"""
    all_lines = _through(lines)
    known: dict[tuple, int] = {}

    def edge(p, q) -> int:
        key = (round(p[0]), round(p[1]), round(q[0]), round(q[1]))
        if key not in known:
            known[key] = _edge(k, p, q)
        return known[key]

    out: list[Loop] = []
    used = set()
    for i, (n, _) in enumerate(all_lines):
        if i in used:
            continue
        side = [j for j, (o, _) in enumerate(all_lines) if abs(n @ o) > 0.9998]
        over = [j for j, (o, _) in enumerate(all_lines) if abs(n @ o) < 0.02]
        used.update(side)
        used.update(over)
        m = np.array([-n[1], n[0]])
        a = sorted({round(all_lines[j][1] * np.sign(n @ all_lines[j][0]), 2) for j in side})
        b = sorted({round(all_lines[j][1] * np.sign(m @ all_lines[j][0]), 2) for j in over})
        if len(a) > 40 or len(b) > 40:
            continue
        for s0 in range(len(a)):
            for s1 in range(s0 + 1, len(a)):
                if a[s1] - a[s0] < 6:
                    continue
                over_ok = [edge(n * a[s0] + m * q, n * a[s1] + m * q) for q in b]
                for t0 in range(len(b)):
                    for t1 in range(t0 + 1, len(b)):
                        if b[t1] - b[t0] < 6 or not over_ok[t0] or not over_ok[t1]:
                            continue
                        c = [n * u + m * v for u, v in ((a[s0], b[t0]), (a[s1], b[t0]), (a[s1], b[t1]), (a[s0], b[t1]))]
                        four = (over_ok[t0], over_ok[t1], edge(c[1], c[2]), edge(c[3], c[0]))
                        if min(four) > 0 and sum(four) >= 7:
                            out.append(Loop("polygon", points=np.array(c)))
    return out


def strips_in(k: Ink, lines: np.ndarray, box: View, circles: list[Loop]) -> list[Loop]:
    """Pairs of parallel lines that run right across the part: slots"""
    around = next((c for c in circles if abs(2 * c.radius - box.w) < 6 and abs(2 * c.radius - box.h) < 6), None)
    whole = []
    for n, c in _through(lines):
        d = np.array([-n[1], n[0]])
        if around:
            t = c - n @ np.array(around.center)
            if abs(t) > around.radius - 4:
                continue
            half, mid = math.sqrt(around.radius**2 - t * t), np.array(around.center) + n * t
            ends = (mid - d * half, mid + d * half)
        else:
            if abs(n[0] * n[1]) > 1e-9:
                continue
            m = n * c + np.abs(d) * (np.array([box.x0 + box.x1, box.y0 + box.y1]) / 2)
            half = np.abs(d) @ np.array([box.w, box.h]) / 2
            ends = (m - np.abs(d) * half, m + np.abs(d) * half)
            at = float(np.abs(n) @ m)
            low, high = (box.x0, box.x1) if abs(n[0]) > 0.5 else (box.y0, box.y1)
            if at < low + 4 or at > high - 4:
                continue
        if _is_edge(k, *ends):
            whole.append((n, c, d))
    far = 4 * max(box.w, box.h)
    out = []
    for i in range(len(whole)):
        for j in range(i + 1, len(whole)):
            (n, a, d), (o, b, _) = whole[i], whole[j]
            b = b * np.sign(n @ o)
            if abs(n @ o) > 0.9998 and 4 < abs(a - b) < 0.6 * max(box.w, box.h):
                m = d * (d @ np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]))
                p = [n * a + m - far * d, n * a + m + far * d, n * b + m + far * d, n * b + m - far * d]
                out.append(Loop("strip", points=np.array(p)))
    return out


def parts_in(k: Ink, lines: np.ndarray, circles: list[Loop]) -> list[Loop]:
    """A circle with a chord drawn across it, once for each side of the chord"""
    out = []
    for n, c in _through(lines):
        d = np.array([-n[1], n[0]])
        for q in circles:
            t = c - n @ np.array(q.center)
            if abs(t) > q.radius - 3:
                continue
            half, mid = math.sqrt(q.radius**2 - t * t), np.array(q.center) + n * t
            if half > 5 and _is_edge(k, mid - d * half, mid + d * half):
                for s in (1.0, -1.0):
                    out.append(Loop("part", center=q.center, radius=q.radius, normal=tuple(s * n), offset=s * c))
    return out


def regular_in(ink: np.ndarray, circles: list[Loop]) -> tuple[list[Loop], list[Loop]]:
    """(circles, regular polygons): a polygon with many corners is first found as a circle"""
    round_, many = [], []
    for c in circles:
        got = _corners_of(ink, c) if c.radius > 30 else None
        (many if got else round_).append(got or c)
    middles = [q.center for q in many]  # pieces of such a polygon also look like large circles beside its centre
    round_ = [c for c in round_ if not any(0.8 < math.dist(c.center, m) < 0.2 * c.radius and c.radius > 60 for m in middles)]
    return round_, many


def _corners_of(ink, c: Loop) -> Loop | None:
    x0, y0, r = int(c.center[0] - c.radius) - 5, int(c.center[1] - c.radius) - 5, c.radius
    x0, y0 = max(x0, 0), max(y0, 0)
    yy, xx = np.nonzero(ink[y0 : int(c.center[1] + r) + 6, x0 : int(c.center[0] + r) + 6])
    dx, dy = xx + x0 - c.center[0], yy + y0 - c.center[1]
    q = np.hypot(dx, dy)
    on = np.abs(q - r) < 3.5
    q, t = q[on], np.arctan2(dy[on], dx[on])
    if len(q) < 40:
        return None

    def miss(d):
        d = np.abs(d)
        return float(np.minimum(d, 2.0).mean())

    plain = miss(q - r)
    best = (plain, None)
    for n in range(9, 73):
        step = 2 * np.pi / n
        if r * (1 - np.cos(step / 2)) < 0.9:
            break
        for turn in np.arange(0, step, step / 24):
            shape = np.cos(step / 2) / np.cos((t - turn) % step - step / 2)
            R = float(np.median(q / shape))
            m = miss(q - R * shape)
            if m < best[0]:
                best = (m, (n, turn, R))
    if best[1] is None or best[0] > 0.93 * plain:
        return None
    n, turn, R = best[1]
    a = turn + np.arange(n) * 2 * np.pi / n
    p = np.c_[c.center[0] + R * np.cos(a), c.center[1] + R * np.sin(a)]
    return Loop("polygon", points=p, center=c.center, radius=R, regular=n, offset=float(turn))


def outlines(k: Ink, plan: View) -> list[Loop]:
    """Every closed outline that the plan view shows"""
    found = circles_in(k.ink, plan)
    circles, many = regular_in(k.ink, found)
    lines = lines_in(k.ink, plan, found)
    everything = lines
    cut = [_trimmed(k, _centred(k.gray, q)) for q in lines]
    lines = np.array([q for q in cut if q is not None and math.dist(q[:2], q[2:]) > 12]).reshape(-1, 4)
    quads = rectangles_in(k, np.vstack([lines, everything]))
    kept: list[Loop] = [*many, *quads]
    for q in polygons_in(lines):
        n = len(q.points)
        if all(_is_edge(k, q.points[i], q.points[(i + 1) % n]) for i in range(n)):
            if not any(_same(q.points, o.points) for o in kept):
                kept.append(q)
    strips = strips_in(k, lines, plan, circles)
    strips += _wider(strips, circles)
    parts = [q for q in parts_in(k, lines, circles) if not any(_on_side(q, o) for o in strips)]
    return [*circles, *kept, *strips, *parts]


def _wider(strips: list[Loop], circles: list[Loop]) -> list[Loop]:
    """A slot through a chamfered step is chamfered as well; its plan view shows only short pieces of that edge"""
    steps = {
        round(abs(a.radius - b.radius), 1)
        for a in circles
        for b in circles
        if 2 < abs(a.radius - b.radius) < 0.5 * a.radius and math.dist(a.center, b.center) < 2
    }
    out = []
    for q in strips:
        p = q.points
        n = (p[3] - p[0]) / math.dist(p[3], p[0])
        out += [Loop("strip", points=p + np.array([-n * d, -n * d, n * d, n * d])) for d in steps]
    return out


def _on_side(part: Loop, strip: Loop) -> bool:
    n = np.array(part.normal)
    return any(abs(n @ p - part.offset) < 2 and abs(n @ q - part.offset) < 2 for p, q in (strip.points[:2], strip.points[2:]))


def _cross(a, b):
    p, q = a[:2], b[:2]
    d, e = a[2:] - a[:2], b[2:] - b[:2]
    det = d[0] * e[1] - d[1] * e[0]
    if abs(det) < 0.12 * np.hypot(*d) * np.hypot(*e):
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / det
    return p + t * d


def _simple(p) -> bool:
    from shapely.geometry import Polygon

    return Polygon(p).is_valid


def _area(p) -> float:
    x, y = p[:, 0], p[:, 1]
    return abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2
