"""From the outlines and layers of a plate or block (in pixels) to its sizes in mm.

The scale is the one at which the measured sizes agree with the numbers printed on the sheet.  A size then gets the
printed number it agrees with; one without a printed number keeps its measured value and is named as measured.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from shapely.ops import unary_union

from core.analysis import layers as L
from core.analysis.layers import Layer, Reading, Wall
from core.analysis.view_ink import Ink, Loop, View, _on_circle, arrange, ink_of, outlines, views_of

log = logging.getLogger(__name__)
DPI = (72, 75, 96, 100, 120, 144, 150, 200, 240, 250, 300, 400, 600)
RATIOS = (0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 3, 4, 5, 10)
ANGLES = (30.0, 45.0, 60.0, 90.0)
REACH = 0.9  # px: a measured size this close to a printed number is that number


@dataclass
class Size:
    kind: str  # diameter | linear | radius
    value: float
    printed: bool
    what: str = ""


@dataclass
class Plate:
    loops: list[Loop]  # mm, from the middle of the plan view, y upwards
    layers: list[Layer]  # mm over the bottom
    solid: list[set[int]]  # per layer: outlines that are material although they lie inside another one
    k: float  # px in a mm
    sizes: list[Size] = field(default_factory=list)
    explained: float = 0.0  # share of the visible edges in the front and side view that the model has
    present: float = 0.0  # share of the edges of the model that are drawn there
    body: object = None  # the solid, once built
    numbers: list[float] = field(default_factory=list)  # printed on the sheet
    also: list[float] = field(default_factory=list)  # numbers a second reading of the sheet gave
    seen: tuple = ()  # (Ink, Reading): the drawn views, for the check of the finished solid
    unused: list[str] = field(default_factory=list)  # outlines of the plan view that are not in the model
    unmatched: list[float] = field(default_factory=list)  # printed numbers that are no size of the model


# --- the numbers on the sheet ---------------------------------------------------------------------------------------


def printed_numbers(gray: np.ndarray) -> list[float]:
    """Numbers on the sheet, upright and turned, read from an enlarged copy without its lines"""
    from concurrent.futures import ThreadPoolExecutor

    from core.importers.ocr import read_words

    lab, _ = ndi.label(gray < 200, np.ones((3, 3)))
    size = np.zeros(int(lab.max()) + 1, bool)
    most = 0.026 * gray.shape[0]
    for i, (y, x) in enumerate(ndi.find_objects(lab), 1):
        size[i] = 2 < max(y.stop - y.start, x.stop - x.start) < most
    text = np.where(ndi.binary_dilation(size[lab], np.ones((3, 3))), gray, 255).astype(np.uint8)
    f = min(3.0, 9000 / max(gray.shape))

    def look(a):
        big = Image.fromarray(a).resize((int(a.shape[1] * f), int(a.shape[0] * f)), Image.LANCZOS)
        return [w.text for w in read_words(np.asarray(big))]

    with ThreadPoolExecutor(2) as pool:
        words = [w for part in pool.map(look, (text, np.rot90(text, -1).copy())) for w in part]
    return numbers_in(words)


def numbers_in(words: list[str]) -> list[float]:
    out = set()
    for w in words:
        if re.search(r"\d{4}|[a-zA-Z]{3,}", w):
            continue
        s = re.split(r"[±\ufffd+]", w.replace(",", "."))[0]
        for m in re.finditer(r"(?<![\d.])\d{1,3}(?:\.\d{1,3})?(?![\d.])", s):
            if float(m[0]) >= 0.5:
                out.add(float(m[0]))
    return sorted(out)


# --- scale ----------------------------------------------------------------------------------------------------------


def _measures(r: Reading) -> list[tuple[float, float]]:
    """(size in px, weight) of what usually has its number on the sheet"""
    out = [(r.plan.w, 3.0), (r.plan.h, 3.0), (r.top - r.base, 2.0)]
    used = {i for y in r.layers for w in y.walls for i in (w.low, w.high)}
    for i in used:
        q = r.loops[i]
        if q.kind == "circle":
            out.append((2 * q.radius, 2.0))
        elif q.kind == "polygon" and not q.regular:
            p = q.points
            out += [(math.dist(p[0], p[1]), 1.0), (math.dist(p[1], p[2]), 1.0)]
        elif q.kind == "strip":
            _, lo, hi = L._strip(q)
            out.append((hi - lo, 1.0))
    zs = [r.base, *[y.z1 for y in r.layers]]
    out += [(b - a, 1.0) for i, a in enumerate(zs) for b in zs[i + 1 :]]
    return [q for q in out if q[0] > 6]


def scale_of(r: Reading, numbers: list[float]) -> float | None:
    """px in a mm: where the most, and the largest, sizes agree with printed numbers"""
    sizes = _measures(r)
    main = [s for s, w in sizes if w >= 2]
    v = np.array([s for s, _ in sizes])
    w = np.array([w for _, w in sizes])
    best = None
    n = np.array([x for x in numbers if x >= 1])
    if len(n) < 2:
        return None
    usual = sorted({dpi / 25.4 * f for dpi in DPI for f in RATIOS})
    tried = {s / x for s in main for x in n if 1.5 < s / x < 80}
    tried |= {u for u in usual if any(abs(u / k - 1) < 0.01 for k in tried)}
    for k in sorted(tried):
        off = np.abs(v[:, None] / k - n[None, :])
        hit = off < np.minimum(0.8 / k, 0.02 * n)[None, :]
        # every number counts once, for the weightiest size it agrees with; large numbers agree less by chance
        got = (np.where(hit, w[:, None], 0).max(0) * np.minimum(n * k / 60, 1.0)).sum()
        got -= 0.5 * float((n * k > 1.6 * max(r.plan.w, r.plan.h)).sum())  # larger than the part: hardly a size of it
        i, j = np.nonzero(hit & (n > 5)[None, :] & (w[:, None] >= 2))
        fine = float((v[i] * n[j]).sum() / (n[j] ** 2).sum()) if len(i) else k  # the large sizes tell most
        nominal = min(usual, key=lambda u: abs(u / fine - 1))
        usually = abs(nominal / fine - 1) < 0.002
        if usually:  # a sheet at its own scale, scanned or saved at a usual resolution
            fine, got = nominal, 1.1 * got
        got -= 0.2 * float(np.mean(np.abs(v[i] / fine - n[j]) * fine)) if len(i) else 1.0
        if best is None or got > best[0]:
            best = (got, fine, int(hit.any(0).sum()) + usually)
    log.debug("Scale: %s", best)
    if best is None or best[2] < 3 or best[0] < 5:
        return None
    return best[1]


# --- sizes ----------------------------------------------------------------------------------------------------------


class _Snap:
    def __init__(self, numbers: list[float], k: float):
        self.n = np.array(sorted(numbers) or [-1e9])
        self.k = k
        self.sizes: dict[tuple, Size] = {}

    def printed(self, v: float, reach: float = REACH) -> float | None:
        i = int(np.abs(self.n - v).argmin())
        near = float(self.n[i])
        return near if abs(near - v) <= min(reach / self.k, 0.03 * near + 0.02) else None

    def plain(self, v: float) -> float:
        """A measured size, at a whole or half mm when that is as likely"""
        half = round(2 * v) / 2
        return half if abs(half - v) <= 0.8 / self.k else round(v, 1 if self.k < 25 else 2)

    def size(self, v: float, kind: str, what: str, factors=(1.0,)) -> float:
        for f in factors:
            p = self.printed(v * f, 1.25 if kind == "diameter" else REACH)
            if p is not None:
                self.note(p, kind if f == 1 else "radius", True, what)
                return p / f
        got = self.plain(v)
        self.note(got, kind, False, what)
        return got

    def note(self, v, kind, printed, what):
        self.sizes.setdefault((kind, round(v, 3)), Size(kind, round(v, 4), printed, what))


def _levels(zs: list[float], s: _Snap) -> dict[float, float]:
    """Heights in mm: printed from the bottom, from the top or between two edges"""
    mm = {z: (z - zs[0]) / s.k for z in zs}
    out = {zs[0]: 0.0}
    top = zs[-1]
    whole = s.printed(mm[top])
    if whole is None:  # the height as the sum of two printed ones
        for z in zs[1:-1]:
            a, b = s.printed(mm[z]), s.printed(mm[top] - mm[z])
            if a and b and a + b > 0 and abs(a + b - mm[top]) < 1.3 * REACH / s.k:
                whole = a + b
                break
    out[top] = whole if whole is not None else s.plain(mm[top])
    s.note(out[top], "linear", whole is not None, "height")
    for z in zs[1:-1]:
        ways = [(abs(p - (mm[z] - mm[a])), out[a] + p, p) for a in out if a < z and (p := s.printed(mm[z] - mm[a]))]
        ways += [(abs(p - (mm[a] - mm[z])), out[a] - p, p) for a in out if a > z and (p := s.printed(mm[a] - mm[z]))]
        if ways:
            _, out[z], p = min(ways)
            s.note(p, "linear", True, "height")
            continue
        up, down = mm[z], mm[top] - mm[z]
        a, b = s.plain(up), s.plain(down)
        by_top = abs(b - down) < abs(a - up)
        out[z] = out[top] - b if by_top else a
        s.note(b if by_top else a, "linear", False, "height")
    return out


def _to_mm(r: Reading, q: Loop, k: float) -> Loop:
    cx, cy = (r.plan.x0 + r.plan.x1) / 2, (r.plan.y0 + r.plan.y1) / 2
    put = lambda p: ((p[0] - cx) / k, -(p[1] - cy) / k)  # noqa: E731
    n = (q.normal[0], -q.normal[1])
    return Loop(
        q.kind,
        points=np.array([put(p) for p in q.points]).reshape(-1, 2),
        center=put(q.center),
        radius=q.radius / k,
        normal=n,
        offset=(q.offset - q.normal[0] * cx - q.normal[1] * cy) / k,
        regular=q.regular,
    )


def _places(loops: list[Loop], s: _Snap, half: tuple[float, float]) -> dict[int, tuple[float, float]]:
    """Middles of the round outlines: on a printed pitch circle, at printed distances from an edge or the middle"""
    out: dict[int, tuple[float, float]] = {}
    at = [(i, q.center) for i, q in enumerate(loops) if q.kind in ("circle", "part") or q.regular]
    rings: dict[float, list[int]] = {}
    for i, c in at:
        d = math.hypot(*c)
        if d > 1.2 / s.k:
            p = s.printed(2 * d, 1.4)
            if p:
                rings.setdefault(p, []).append(i)
    for i, c in at:
        d = math.hypot(*c)
        if d <= 1.2 / s.k:
            out[i] = (0.0, 0.0)
            continue
        ring = next((p for p, who in rings.items() if i in who and len({_spot(loops[j].center) for j in who}) > 1), None)
        if ring:
            a = math.degrees(math.atan2(c[1], c[0]))
            step = 15 * round(a / 15)
            a = step if abs(a - step) * math.pi / 180 * d < 1.2 / s.k else a
            out[i] = (ring / 2 * math.cos(math.radians(a)), ring / 2 * math.sin(math.radians(a)))
            s.note(ring, "diameter", True, "pitch circle")
        else:
            out[i] = (_along(c[0], half[0], s), _along(c[1], half[1], s))
    return out


def _spot(c):
    return round(c[0]), round(c[1])


def _along(v: float, half: float, s: _Snap) -> float:
    """A position between the two edges at ± half"""
    if abs(v) < REACH / s.k:
        return 0.0
    for base, sign in ((0.0, math.copysign(1, v)), (-half, 1), (half, -1)):
        p = s.printed((v - base) * sign)
        if p:
            s.note(p, "linear", True, "position")
            return base + sign * p
    if abs(s.plain(abs(v)) * 2 % 1) < 1e-6:
        s.note(s.plain(abs(v)), "linear", False, "position")
        return math.copysign(s.plain(abs(v)), v)
    ways = [(base, sign, (v - base) * sign) for base, sign in ((0.0, math.copysign(1, v)), (-half, 1), (half, -1))]
    base, sign, d = min(ways, key=lambda w: abs(s.plain(w[2]) - w[2]))
    s.note(s.plain(d), "linear", False, "position")
    return base + sign * s.plain(d)


def _sized(loops: list[Loop], used: set[int], s: _Snap, half) -> list[Loop]:
    places = _places([q if i in used else Loop("none") for i, q in enumerate(loops)], s, half)
    radii: dict[float, float] = {}
    out = []
    for i, q in enumerate(loops):
        if i not in used:
            out.append(q)
            continue
        if q.kind in ("circle", "part"):
            r = next((v for u, v in radii.items() if abs(u - q.radius) < 0.6 / s.k), None)
            if r is None:
                r = s.size(2 * q.radius, "diameter", "diameter", (1.0, 0.5)) / 2
                radii[q.radius] = r
            c = places[i]
            off = q.offset
            if q.kind == "part":
                t = off - float(np.dot(q.normal, q.center))
                off = float(np.dot(q.normal, c)) + (0.0 if abs(t) < 1.2 / s.k else s.plain(t))
            out.append(replace(q, center=c, radius=r, offset=off))
        elif q.kind == "strip":
            n, lo, hi = L._strip(q)
            w = s.size(hi - lo, "linear", "slot width")
            m = _along((lo + hi) / 2, half[0] if abs(n[0]) > 0.5 else half[1], s)
            d = np.array([n[1], -n[0]])
            e = 4 * max(half)
            a, b = n * (m - w / 2), n * (m + w / 2)
            out.append(replace(q, points=np.array([a - e * d, a + e * d, b + e * d, b - e * d])))
        else:
            out.append(_polygon(q, s, half, places.get(i)))
    return out


def _polygon(q: Loop, s: _Snap, half, place) -> Loop:
    p = q.points
    n = len(p)
    if q.regular or (n in (5, 6, 8) and _is_regular(p, 1.5 / s.k)):
        n = q.regular or n
        c = place or (_along(p[:, 0].mean(), half[0], s), _along(p[:, 1].mean(), half[1], s))
        r = q.radius if q.regular else float(np.hypot(*(p - p.mean(0)).T).mean())
        flat = 2 * r * math.cos(math.pi / n)
        got = s.printed(flat) or (None if s.printed(2 * r) else s.plain(flat))
        if n % 2 == 0 and got:
            s.note(got, "linear", s.printed(flat) is not None, "across flats")
            r = got / 2 / math.cos(math.pi / n)
        else:
            r = s.size(2 * r, "diameter", "across corners") / 2
        a = math.atan2(*(p[0] - (q.center if q.regular else p.mean(0)))[::-1])
        step = math.pi / n
        near = step * round(a / step)
        a = near if abs(a - near) * r < 1.5 / s.k else a
        t = a + np.arange(n) * 2 * math.pi / n
        return replace(q, center=c, radius=r, points=np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)])
    if n == 4:
        e, f = p[1] - p[0], p[2] - p[1]
        if abs(e @ f) < 0.02 * np.hypot(*e) * np.hypot(*f):
            a = s.size(float(np.hypot(*e)), "linear", "length")
            b = s.size(float(np.hypot(*f)), "linear", "length")
            turn = math.degrees(math.atan2(e[1], e[0]))
            near = 15 * round(turn / 15)
            turn = math.radians(near if abs(turn - near) < 1.5 else turn)
            u, v = np.array([math.cos(turn), math.sin(turn)]), np.array([-math.sin(turn), math.cos(turn)])
            v = v * np.sign(v @ f)
            m = p.mean(0)
            if abs(u[0] * u[1]) < 1e-9:
                span = np.abs(u) * a + np.abs(v) * b
                c = np.array([_edge_along(m[i], span[i], half[i], s) for i in (0, 1)])
            else:
                c = m
            return replace(q, points=np.array([c - u * a / 2 - v * b / 2, c + u * a / 2 - v * b / 2,
                                               c + u * a / 2 + v * b / 2, c - u * a / 2 + v * b / 2]))  # fmt: skip
    return replace(q, points=np.array([[s.plain(x), s.plain(y)] for x, y in p]))


def _edge_along(m: float, span: float, half: float, s: _Snap) -> float:
    """Middle of a rectangle: in the middle of the part, or with one side on an edge of it or at a printed place"""
    if abs(m) < REACH / s.k:
        return 0.0
    for sign in (-1, 1):  # flush with an edge
        if abs(m + sign * span / 2 - sign * half) < 1.2 / s.k:
            return sign * (half - span / 2)
    ways = []
    for sign in (-1, 1):
        for side in (-1, 0, 1):
            d = half - sign * (m + side * span / 2)  # from the edge of the part at that side
            p = s.printed(d)
            ways.append((0 if p else 1, abs((p or s.plain(d)) - d), sign * (half - (p or s.plain(d))) - side * span / 2))
    printed, _, got = min(ways)
    s.note(half - abs(got) - span / 2, "linear", not printed, "position")
    return got


def _is_regular(p, tol) -> bool:
    d = p - p.mean(0)
    r = np.hypot(*d.T)
    e = np.hypot(*(p - np.roll(p, 1, axis=0)).T)
    return np.ptp(r) < 2 * tol and np.ptp(e) < 3 * tol


# --- layers ---------------------------------------------------------------------------------------------------------


def _roles(r: Reading) -> tuple[list[Layer], list[set[int]]]:
    """An outline that is material by itself in the layer above or below is material where it runs into the part, too:
    the lines inside show a body that was joined to it, not a hole.  Pieces of such an outline count as the whole."""
    layers = [replace(y, walls=list(y.walls)) for y in r.layers]
    forced: list[set[int]] = [set() for _ in layers]
    free: list[set[int]] = []
    for y in layers:
        areas = {w.low: L.area_of(r.loops[w.low]) for w in y.walls if r.loops[w.low].kind != "strip"}
        free.append(
            {i for i, a in areas.items() if r.loops[i].kind == "polygon"
             and not any(j != i and b.area > a.area and L._inside(a, b) for j, b in areas.items())}
        )  # fmt: skip
    for order in (range(1, len(layers)), range(len(layers) - 2, -1, -1)):
        step = -1 if order.step > 0 else 1
        for n in order:
            y = layers[n]
            for i in free[n + step] | forced[n + step]:
                whole = L.area_of(r.loops[i])
                own = {w.low: L.area_of(r.loops[w.low]) for w in y.walls if r.loops[w.low].kind == "polygon"}
                part = [j for j, a in own.items() if a.area < 1.02 * whole.area and L._inside(a, whole)]
                if part and unary_union([own[j] for j in part]).area > 0.95 * whole.area and not (part == [i] and i in free[n]):
                    y.walls = [w for w in y.walls if w.low not in part] + [Wall(i, i)]
                    forced[n].add(i)
    return layers, forced


def _fit_rounds(layers: list[Layer], loops: list[Loop], s: _Snap) -> None:
    """Rounded edges are arcs with one radius; a cone under one runs into it without an edge"""
    for n, y in enumerate(layers):
        for w in y.walls:
            if w.shape not in ("round_in", "round_out"):
                continue
            a, b = loops[w.low], loops[w.high]
            d = abs(L.offset_of(a, b) or 0.0)
            if not d:
                continue
            size = s.printed(d) or s.plain(d)
            s.note(size, "radius", s.printed(d) is not None, "rounded edge")
            w.size = size
            if a.kind == "polygon" and not a.regular:  # both outlines are printed or measured by themselves: keep the outer one
                big, small = (w.low, w.high) if L.area_of(a).area > L.area_of(b).area else (w.high, w.low)
                loops[small] = _inwards(loops[big], loops[small], size)
            if a.kind == "circle":
                keep, move = (w.low, w.high) if a.radius > b.radius else (w.high, w.low)
                loops[move] = replace(loops[move], radius=loops[keep].radius - size)
            flat = y.z1 if w.shape == "round_in" else y.z0
            step = -1 if w.shape == "round_in" else 1
            other = next((v for v in (layers[n + step].walls if 0 <= n + step < len(layers) else ())
                          if v.shape == "line" and {v.low, v.high} & {w.low, w.high}), None)  # fmt: skip
            if other is None or a.kind != "circle":
                cut = flat + step * size
                if abs(cut - (y.z0 if step < 0 else y.z1)) < 3 / s.k:
                    _move(layers, y.z0 if step < 0 else y.z1, cut)
                continue
            # the tangent from the foot of the cone to the arc
            top = loops[w.high if step < 0 else w.low].radius
            foot = other.low if step < 0 else other.high
            pr, pz = loops[foot].radius, (other.z0 if step < 0 else other.z1)
            cr, cz = top, flat + step * size
            dr, dz = pr - cr, (pz - cz) * -step  # seen from the centre of the arc, upwards = to the flat side
            far = math.hypot(dr, dz)
            if far <= size:
                continue
            t = math.atan2(dz, dr) + math.acos(size / far)
            end = Loop("circle", center=loops[foot].center, radius=cr + size * math.cos(t))
            loops.append(end)
            z = cz - step * size * math.sin(t)
            _move(layers, y.z0 if step < 0 else y.z1, z)
            old = {other.low, other.high}
            for q in layers:
                for v in q.walls:
                    if v.shape == "line" and {v.low, v.high} == old:
                        v.low, v.high = (foot, len(loops) - 1) if step < 0 else (len(loops) - 1, foot)


def _inwards(q: Loop, like: Loop, d: float) -> Loop:
    got = np.array(L.area_of(q).buffer(-d, join_style="mitre").exterior.coords)[:-1]
    return replace(like, points=got) if len(got) == len(like.points) else like


def _move(layers: list[Layer], z: float, to: float) -> None:
    for q in layers:
        for o in (q, *q.walls):
            if abs(o.z0 - z) < 1e-9:
                o.z0 = to
            if abs(o.z1 - z) < 1e-9:
                o.z1 = to


def _even_bevels(layers: list[Layer], loops: list[Loop], s: _Snap) -> None:
    """A bevel drawn as high as it is wide is one of 45°"""
    for y in layers:
        for w in y.walls:
            d = abs(L.offset_of(loops[w.low], loops[w.high]) or 0.0) if w.shape == "line" else 0.0
            h = y.z1 - y.z0
            if d and abs(w.z0 - y.z0) < 1e-9 and abs(w.z1 - y.z1) < 1e-9 and 0 < abs(d - h) < 1.2 / s.k:
                if y is layers[0]:
                    _move(layers, y.z1, y.z0 + d)
                elif y is layers[-1]:
                    _move(layers, y.z0, y.z1 - d)
                break


def _whole(r: Reading) -> View:
    """The plan view without the ends of centre lines that touch it"""
    b = [L.area_of(r.loops[i]).bounds for y in r.layers for w in y.walls for i in (w.low, w.high) if r.loops[i].kind != "strip"]
    if not b:
        return r.plan
    x0, y0, x1, y1 = min(q[0] for q in b), min(q[1] for q in b), max(q[2] for q in b), max(q[3] for q in b)
    return View(x0, y0, x1, y1)


def to_mm(r: Reading, numbers: list[float]) -> Plate | None:
    r = replace(r, plan=_whole(r))
    k = scale_of(r, numbers)
    if k is None:
        return None
    s = _Snap(numbers, k)
    layers, solid = _roles(r)
    zs = _levels([r.base, *[y.z1 for y in r.layers]], s)
    zs[0.0] = 0.0
    used = {i for y in layers for w in y.walls for i in (w.low, w.high)}
    loops = [_to_mm(r, q, k) for q in r.loops]
    half = tuple(s.size(v / k, "linear", w, (1.0, 0.5)) / 2 for v, w in ((r.plan.w, "width"), (r.plan.h, "depth")))
    loops = _sized(loops, used, s, half)
    made = []
    for y in layers:
        walls = [replace(w, z0=zs[w.z0], z1=zs[w.z1]) if w.shape != "straight" else replace(w, z0=0, z1=0) for w in y.walls]
        made.append(Layer(zs[y.z0], zs[y.z1], walls, y.miss))
    if any(y.z1 - y.z0 <= 0 for y in made):
        return None
    _fit_rounds(made, loops, s)
    _even_bevels(made, loops, s)
    p = Plate(loops, made, solid, k, list(s.sizes.values()))
    p.explained, p.present = _agreement(r, p)
    p.unmatched = _not_in(p, numbers)
    return p


def _not_in(p: Plate, numbers: list[float]) -> list[float]:
    """Printed numbers that are no size of the model and no distance between two places of it"""
    own = {q.value for q in p.sizes}
    places: list[set[float]] = [{0.0}, {0.0}, {z for y in p.layers for z in (y.z0, y.z1)}]
    for q in (p.loops[i] for y in p.layers for w in y.walls for i in (w.low, w.high)):
        if q.kind == "strip":
            n, lo, hi = L._strip(q)
            for a in (0, 1):
                places[a] |= {lo, hi} if abs(n[a]) > 0.999 else set()
            continue
        b = L.area_of(q).bounds
        for a in (0, 1):
            places[a] |= {b[a], b[a + 2], *((q.center[a],) if q.radius else ())}
        own |= {q.radius, 2 * q.radius} if q.radius else set()
        if len(q.points):
            own |= {float(x) for x in np.hypot(*(q.points - np.roll(q.points, 1, axis=0)).T)}
    big = max(max(s) - min(s) for s in places)
    for s in places:
        own |= {abs(a - b) for a in s for b in s}
    have = np.array(sorted(own))
    return [n for n in numbers if 2 <= n <= 1.05 * big and n not in ANGLES and np.abs(have - n).min() > 0.03]


def section_at(p: Plate, n: int, z: float):
    """The material of layer n at height z"""
    y = p.layers[n]
    cut, plain, extra = [], [], []
    for w in y.walls:
        t = (z - w.z0) / (w.z1 - w.z0) if w.z1 > w.z0 else 0.0
        a = L.area_of(L.between(p.loops[w.low], p.loops[w.high], w.share(t)))
        kind = p.loops[w.low].kind
        (cut if kind == "strip" else extra if w.low in p.solid[n] else plain).append((kind, a))
    s = L.section(plain)
    if extra:
        s = s.union(unary_union([a for _, a in extra]))
    return s.difference(unary_union([a for _, a in cut])) if cut else s


def _agreement(r: Reading, p: Plate) -> tuple[float, float]:
    """The finished model against the front and side view, both ways"""
    from shapely import affinity

    cx, cy = (r.plan.x0 + r.plan.x1) / 2, (r.plan.y0 + r.plan.y1) / 2
    want = got = have = lost = 0.0
    for n, y in enumerate(p.layers):
        z0, z1 = r.base + y.z0 * p.k, r.base + y.z1 * p.k
        rows = [(z0 + z1) / 2] if z1 - z0 < 9 else np.linspace(z0 + 3.5, z1 - 3.5, int(np.clip((z1 - z0) / 6, 2, 12)))
        for row in rows:
            s = section_at(p, n, (float(row) - r.base) / p.k)
            s = affinity.affine_transform(s, [p.k, 0, 0, -p.k, cx, cy])
            for v, axis in ((r.rows[0], 0), (r.rows[1], 1)):
                if v is None:
                    continue
                i = min(int(round(row)), len(v.lines) - 1)
                at, bold = v.lines[i]
                e = v.column(L.edges_of(s, axis))
                near = np.abs(e[:, None] - at[None, :]).min(0) < 3 if len(e) and len(at) else np.zeros(len(at), bool)
                weigh = y.z1 - y.z0  # every mm of height counts the same
                weigh /= len(rows)
                want += weigh * bold.sum()
                got += weigh * (bold & near).sum()
                have += weigh * len(e)
                lost += weigh * v.missing(e, i, 3.0)
    return (got / want if want else 0.0), (1 - lost / have if have else 0.0)


def _unused(k: Ink, r: Reading, p: Plate) -> list[str]:
    """Circles drawn as visible edges in the plan view that the model does not have"""
    used = [r.loops[i] for y in r.layers for w in y.walls for i in (w.low, w.high)]
    out = []
    for q in r.loops:
        near = (o for o in used if o.radius and math.dist(o.center, q.center) < 3)
        if q.kind != "circle" or any(abs(o.radius - q.radius) < 3 for o in near):
            continue
        if _on_circle(k.bold, *q.center, q.radius).mean() > 0.8:
            out.append(f"Ø{2 * q.radius / p.k:.3g}")
    return out


def _outline_width(gray: np.ndarray) -> int:
    """Width in px of the widest kind of long level or upright line that is common on the sheet"""
    count = np.zeros(20, int)
    dark = gray < 128
    for a in (dark, dark.T):
        e = np.diff(np.pad(ndi.binary_opening(a, np.ones((1, 60))).astype(np.int8), ((1, 1), (0, 0))), axis=0).T
        count += np.bincount(np.clip(np.nonzero(e == -1)[1] - np.nonzero(e == 1)[1], 0, 19), minlength=20)
    common = np.flatnonzero(count[:13] > 0.12 * max(count[:13].sum(), 1))
    return int(common[-1]) if len(common) else 0


def _smaller(gray: np.ndarray, f: float) -> np.ndarray:
    from PIL import Image

    im = Image.fromarray(gray)
    return np.asarray(im.resize((round(im.width * f), round(im.height * f)), Image.BOX))


def read_plate(gray: np.ndarray, numbers: list[float] | None = None) -> Plate | None:
    """The part of a sheet that shows a plan view with a front and a side view, or None"""
    sheet, wide = gray, _outline_width(gray)
    if wide > 3:  # the readers below look for outlines about 3 px wide
        gray = _smaller(gray, 3.0 / wide)
    k = ink_of(gray)
    if k is None:
        return None
    seen = arrange(views_of(k))
    if seen is None:
        return None
    plan, front, side, turn = seen
    if min(plan.w, plan.h) < 60 or front.h < 12:
        return None
    loops = outlines(k, plan)
    if not loops or len(loops) > 400:
        return None
    r = L.read_layers(k, loops, plan, front, side, turn)
    if not all(y.walls for y in r.layers):
        return None
    if numbers is None:
        numbers = printed_numbers(sheet)  # small print is lost in the reduced one
    p = to_mm(r, numbers)
    if p is not None:
        p.unused = _unused(k, r, p)
        p.seen, p.numbers = (k, r), list(numbers)
        log.debug("Plate: %.4f px/mm, explained %.3f, present %.3f", p.k, p.explained, p.present)
    return p


__all__ = ["Plate", "Size", "numbers_in", "read_plate", "section_at"]
