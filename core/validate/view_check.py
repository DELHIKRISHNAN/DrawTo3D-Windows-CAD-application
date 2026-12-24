"""Check of a finished solid against the drawn views of its sheet.

The solid is projected as a CAD program draws it, visible and hidden edges, and laid over the picture.  Both ways count:
an edge of the model that is not drawn, and an outline on the sheet that the model has not.  Nothing here uses how the
solid was read; it only needs the scale and the place of every view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

REACH = 2.5  # px between an edge of the model and its line
STEP = 0.5  # px between the points an edge is sampled at


@dataclass
class ViewResult:
    name: str
    drawn: float  # share of the visible edges of the model that are drawn
    known: float  # share of the drawn outlines that are edges of the model
    not_drawn: list[tuple[float, float, float]] = field(default_factory=list)  # longest gaps: (mm, x, y on the sheet in px)
    not_built: list[tuple[float, float, float]] = field(default_factory=list)
    offs: list[tuple[float, float, float]] = field(default_factory=list)  # (mm beside its line, x, y) of every edge measured
    hidden: float = 1.0  # share of the hidden edges that are drawn
    scale: float = 1.0  # px in a mm
    middle: tuple[float, float] = (0.0, 0.0)  # px where the axis of a turned part is
    lost: list[tuple[float, float, float]] = field(default_factory=list)  # edges without any line, hidden ones too
    blind: list[tuple[float, float, float]] = field(default_factory=list)  # edges that could not be measured
    picture: tuple = ()  # (points of the drawn lines, edges of the model), px, for the Check tab
    bold: float = 1.0  # share of the visible edges that are drawn as outlines, not as hidden or thin lines


def project(solid, toward, right) -> dict[str, list[np.ndarray]]:
    """Edges of a solid seen from ``toward``: {visible, smooth, hidden: lists of points (x to the right, y up)}"""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepLib import BRepLib
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    BRepLib.EncodeRegularity_s(solid.wrapped)  # the seam of a round face is no edge
    algo = HLRBRep_Algo()
    algo.Add(solid.wrapped)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*toward), gp_Dir(*right))))
    algo.Update()
    algo.Hide()
    get = HLRBRep_HLRToShape(algo)
    out: dict[str, list[np.ndarray]] = {"visible": [], "smooth": [], "hidden": []}
    for kind, shapes in (
        ("visible", (get.VCompound(), get.OutLineVCompound())),
        ("smooth", (get.Rg1LineVCompound(), get.RgNLineVCompound())),
        ("hidden", (get.HCompound(), get.OutLineHCompound(), get.Rg1LineHCompound())),
    ):
        for shape in shapes:
            if shape is None or shape.IsNull():
                continue
            BRepLib.BuildCurves3d_s(shape)
            ex = TopExp_Explorer(shape, TopAbs_EDGE)
            while ex.More():
                c = BRepAdaptor_Curve(TopoDS.Edge_s(ex.Current()))
                pts = GCPnts_QuasiUniformDeflection(c, 0.01)
                if pts.IsDone() and pts.NbPoints() > 1:
                    q = [pts.Value(i + 1) for i in range(pts.NbPoints())]
                    out[kind].append(np.array([(a.X(), a.Y()) for a in q]))
                ex.Next()
    return out


def _sampled(lines: list[np.ndarray], step: float) -> list[np.ndarray]:
    out = []
    for q in lines:
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        if s[-1] > 1e-6:
            t = np.linspace(0, s[-1], max(int(s[-1] / step), 1) + 1)
            out.append(np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])])
    return out


def compare_view(name: str, edges: dict, place, box, ink, k: float, stretch: float = 0.0) -> ViewResult:
    """``place`` turns mm of the projection into px of the sheet; ``box`` = (x0, y0, x1, y1) of the drawn view"""
    any_ink, covered = ink.gray < 200, ink.whole & ~ink.ink
    h, w = any_ink.shape
    sets = {n: [place(q) for q in _sampled(v, STEP / k)] for n, v in edges.items()}
    move, about, size = _placed(ink.gray, sets["visible"] + ([] if stretch else sets["hidden"]), stretch)
    sets = {n: [(q - about) * size + about + move for q in v] for n, v in sets.items()}
    far = ndi.distance_transform_edt(~any_ink)
    solid_line = ndi.binary_dilation(ink.bold, np.ones((3, 3)), iterations=2)
    covered = ndi.binary_dilation(covered, np.ones((3, 3)), iterations=2)

    def at(field_, q):
        x, y = np.clip(np.round(q).astype(int).T, 0, [[w - 1], [h - 1]])
        return field_[y, x]

    share, gaps, offs, seen_bold = {}, [], [], 0
    lost, blind = [], []
    shown = np.ones((h, w), bool)
    for q in sets["visible"]:
        x, y = np.clip(np.round(q).astype(int).T, 0, [[w - 1], [h - 1]])
        shown[y, x] = False
    shown = ndi.distance_transform_edt(shown)
    for kind in ("visible", "hidden"):
        total = good = 0
        for q in sets[kind]:
            bad = (at(far, q) > REACH) & ~at(covered, q)
            total, good = total + len(q), good + (~bad).sum()
            if kind == "visible":
                gaps += [((b - a) * STEP / k, *q[(a + b) // 2]) for a, b in _runs(bad)]
                seen_bold += int(at(solid_line, q).sum())
        if stretch:  # a scan with hatching: only edges that stand alone are measured, and the others counted
            for q in sets[kind] if kind == "visible" else []:
                o = _beside(ink.gray, q)
                row = offs if o is not None else blind
                if o is not None or len(q) * STEP >= 9:
                    row.append(((abs(float(np.median(o[1]))) if o is not None else len(q) * STEP) / k, *q[len(q) // 2]))
            found = []
        else:
            found = _against_strokes(ink.gray, sets[kind], kind == "hidden")
        for q, (off, blank) in zip(sets[kind], found, strict=False):
            long = len(q) * STEP
            if long < 4:
                continue
            where = q[len(q) // 2]
            if blank > 0.6 and long >= 10 and not at(covered, q).any():
                lost.append((long / k, *where))
            elif off is None:
                blind.append((long / k, *where))
            # a short edge, or a hidden one that runs into a visible one, cannot be told more finely than this
            elif off < 1.25 and (long < 12 or (kind == "hidden" and np.median(at(shown, q)) < 6)):
                offs.append((min(off, 0.5) / k, *where))
            else:
                offs.append((off / k, *where))
        if kind == "visible":
            bold = seen_bold / max(total, 1)
        share[kind] = good / total if total else 1.0
    # the other way: outlines of the sheet
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    m = 4
    x0, y0, x1, y1 = max(x0 - m, 0), max(y0 - m, 0), min(x1 + m + 1, w), min(y1 + m + 1, h)
    have = np.ones((y1 - y0, x1 - x0), bool)
    for v in sets.values():
        for q in v:
            c = np.round(q - (x0, y0)).astype(int)
            c = c[(c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 0] < x1 - x0) & (c[:, 1] < y1 - y0)]
            have[c[:, 1], c[:, 0]] = False
    near = ndi.distance_transform_edt(have) <= REACH + 1.5 if not have.all() else ~have
    part = ink.thick[y0:y1, x0:x1]
    core = ndi.binary_dilation(ndi.binary_opening(ink.gray[y0:y1, x0:x1] < 150, np.ones((3, 3))), np.ones((3, 3)))
    lab, n = ndi.label(part, np.ones((3, 3)))  # a frame or symbol beside the part touches none of its lines
    apart = np.ones(n + 1, bool)
    apart[np.unique(lab[near])] = False
    inside = ndi.binary_fill_holes(ndi.binary_dilation(~have, np.ones((3, 3))))
    share_in = ndi.mean(inside, lab, np.arange(n + 1)) if n else np.zeros(1)
    part &= ~(apart & (np.nan_to_num(share_in) < 0.1))[lab]
    left = part & ~near
    ys, xs = np.nonzero(any_ink[y0:y1, x0:x1])
    lab, n = ndi.label(left, np.ones((3, 3)))
    extra = []
    for i, s in enumerate(ndi.find_objects(lab), 1):
        size = math.hypot(s[0].stop - s[0].start, s[1].stop - s[1].start)
        if size > 5 and core[s][lab[s] == i].mean() > 0.4:  # frames of symbols are thinner than outlines
            extra.append((size / k, x0 + (s[1].start + s[1].stop) / 2, y0 + (s[0].start + s[0].stop) / 2))
    return ViewResult(
        name,
        share["visible"],
        1 - left.sum() / max(part.sum(), 1),
        sorted(gaps, reverse=True)[:5],
        sorted(extra, reverse=True)[:5],
        sorted(offs, reverse=True),
        share["hidden"],
        k,
        picture=(np.c_[xs + x0, ys + y0][:: max(len(xs) // 9000, 1)], sets["visible"] + sets["smooth"]),
        bold=bold,
        lost=sorted(lost, reverse=True),
        blind=sorted(blind, reverse=True),
    )


def _placed(gray: np.ndarray, edges: list[np.ndarray], stretch: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """(move, about, size) of a view as it really lies: a symbol at its rim moves the frame around it, and all of its
    lines alike; paper stretches a little when it is copied and scanned, by ``stretch`` at the most"""
    move, size = np.zeros(2), 1.0
    if not edges:
        return move, np.zeros(2), size
    about = np.concatenate(edges).mean(0)
    for _ in range(4):
        now = [(q - about) * size + about + move for q in edges]
        got = [(q, o) for q in now if (o := _beside(gray, q, full=True)) is not None]
        if not got:
            break
        n, o = np.concatenate([g[1][0] for g in got]), np.concatenate([g[1][1] for g in got])
        at = np.concatenate([g[1][2] for g in got]) - about
        a = np.c_[n, (n * at).sum(1)] if stretch else n
        t = np.zeros(a.shape[1])
        for _again in range(8):  # most of the edges decide, not a wrong one
            w = 1 / np.maximum(np.abs(o - a @ t), 0.1)
            t = np.linalg.solve((a * w[:, None]).T @ a + 1e-6 * np.eye(len(t)), (a * w[:, None]).T @ o)
        move = move + t[:2]
        size *= 1 + (t[2] if stretch else 0.0)
        if np.abs(t[:2]).max() < 0.02:
            break
    if np.hypot(*move) > 5 or abs(size - 1) > stretch:
        return np.zeros(2), about, 1.0
    return move, about, size


def _beside(gray: np.ndarray, q: np.ndarray, reach: float = 4.0, full: bool = False) -> tuple | None:
    """(directions across the edge, how far in px the middle of its line lies that way), from the shades of grey; None
    where other lines are too near to tell"""
    if len(q) * STEP < 9:
        return None
    d = np.gradient(q, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    side = np.c_[-d[:, 1], d[:, 0]]
    mid = slice(6, -6) if len(q) > 24 else slice(3, -3)
    off = np.arange(-reach, reach + 0.1, 0.5)
    at = q[mid][:, None, :] + off[None, :, None] * side[mid][:, None, :]
    x0, y0 = np.maximum(at.min((0, 1)).astype(int) - 1, 0)  # only the piece of the sheet around this edge
    x1, y1 = at.max((0, 1)).astype(int) + 3
    piece = gray[y0:y1, x0:x1].astype(np.float32)
    if not piece.size:
        return None
    dark = 255.0 - ndi.map_coordinates(piece, [at[..., 1] - y0, at[..., 0] - x0], order=1, mode="nearest")
    peak = dark.max(1)
    clear = (peak > 50) & (dark[:, 0] < 0.25 * peak) & (dark[:, -1] < 0.25 * peak)
    if clear.sum() < max(8, 0.15 * len(peak)):
        return None
    dark = dark[clear]
    if ((dark > 0.5 * dark.max(1)[:, None]).sum(1) > 9).mean() > 0.3:  # two lines side by side
        return None
    got = side[mid][clear], (dark * off).sum(1) / dark.sum(1)
    return (*got, q[mid][clear]) if full else got


def _against_strokes(gray: np.ndarray, edges: list[np.ndarray], pale: bool = False) -> list[tuple[float | None, float]]:
    """For every edge (px beside the stroke it belongs to, None when that cannot be told; share without any ink near).
    Where two lines have run into one stroke the edge may lie anywhere a line of the usual width fits into it."""
    off = np.arange(-5, 5.01, 0.25)
    got = []
    for q in edges:
        if len(q) < 8:
            got.append((np.zeros((0, 2)), 0.0))
            continue
        cut = min(6, len(q) // 5)
        d = np.gradient(q, axis=0)
        d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        side = np.c_[-d[:, 1], d[:, 0]][cut : len(q) - cut]
        at = q[cut : len(q) - cut, None, :] + off[None, :, None] * side[:, None, :]
        x0, y0 = np.maximum(at.min((0, 1)).astype(int) - 1, 0)
        x1, y1 = at.max((0, 1)).astype(int) + 3
        piece = gray[y0:y1, x0:x1].astype(np.float32)
        if not piece.size:
            got.append((np.zeros((0, 2)), 1.0))
            continue
        dark = 255.0 - ndi.map_coordinates(piece, [at[..., 1] - y0, at[..., 0] - x0], order=1, mode="nearest")
        ends, none = [], 0
        limit = np.full(len(dark), 55.0) if pale else 0.5 * np.maximum(dark.max(1), 110)  # dashes beside a bold line
        for on in dark > limit[:, None]:
            e = np.flatnonzero(np.diff(np.pad(on.astype(np.int8), 1)))
            a, b = e[::2], e[1::2] - 1
            if not len(a):
                none += 1
                continue
            j = np.where((off[a] <= 0) & (off[b] >= 0), 0, np.minimum(abs(off[a]), abs(off[b]))).argmin()
            if a[j] > 0 and b[j] < len(off) - 1:  # else a line that runs across
                ends.append((off[a[j]] - 0.125, off[b[j]] + 0.125))
        got.append((np.array(ends).reshape(-1, 2), none / len(dark)))
    every = np.concatenate([g[0] for g in got]) if got else np.zeros((0, 2))
    if not len(every):
        return [(None, blank) for _, blank in got]
    width = np.percentile(every[:, 1] - every[:, 0], 30)
    out = []
    for ends, blank in got:
        if len(ends) < 4:
            out.append((None, blank))
            continue
        mid = ends.mean(1)
        lo, hi = np.minimum(ends[:, 0] + width / 2, mid), np.maximum(ends[:, 1] - width / 2, mid)
        out.append((float(np.median(np.maximum(np.maximum(lo, -hi), 0))), blank))
    return out


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    e = np.diff(np.pad(on.astype(np.int8), 1))
    return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1), strict=True))


def check_plate(p) -> list[ViewResult]:
    """The solid of a plate against its plan, front and side view"""
    ink, r = p.seen
    k, solid = p.k, p.body
    cx, cy = (r.plan.x0 + r.plan.x1) / 2, (r.plan.y0 + r.plan.y1) / 2
    fx = r.front.x0 + cx - r.plan.x0
    base = r.front.y1 - r.base
    box = lambda v: (v.x0, v.y0, v.x1, v.y1)  # noqa: E731
    put = lambda x, y: lambda q: q * (k, -k) + (x, y)  # noqa: E731
    out = [
        compare_view("plan", project(solid, (0, 0, 1), (1, 0, 0)), put(cx, cy), box(r.plan), ink, k),
        compare_view("front view", project(solid, (0, -1, 0), (1, 0, 0)), put(fx, base), box(r.front), ink, k),
    ]
    if r.side is not None:
        way = (1, 0, 0) if r.turn < 0 else (-1, 0, 0)
        across = (0, 1, 0) if r.turn < 0 else (0, -1, 0)
        sx, sb = (r.side.x0 + r.side.x1) / 2, r.side.y1 - r.base
        out.append(compare_view("side view", project(solid, way, across), put(sx, sb), box(r.side), ink, k))
    return out


# --- finding a view on the sheet ------------------------------------------------------------------------------------
RATIOS = (1.0, 0.5, 2.0, 0.2, 0.25, 0.4, 2.5, 5.0, 1 / 1.5, 0.75)
WORK = 4.0  # px in a mm of the model while searching


@dataclass
class Found:
    share: float  # share of the visible edges that lie on a line there
    k: float  # px in a mm
    turn: int  # quarter turns
    at: np.ndarray  # px that is added to the turned and scaled projection

    def place(self, q: np.ndarray) -> np.ndarray:
        return _turned(q, self.turn) * self.k + self.at


def _turned(q: np.ndarray, turn: int) -> np.ndarray:
    q = q * (1, -1)
    for _ in range(turn):
        q = np.c_[-q[:, 1], q[:, 0]]
    return q


def find_view(gray: np.ndarray, edges: dict, scales, turns=(0, 1, 2, 3)) -> Found | None:
    """Where on the sheet the edges of a projection are drawn, over all places"""
    from scipy.signal import fftconvolve

    lines = np.concatenate(_sampled(edges["visible"], 0.2))
    best = None
    for k in scales:
        f = min(WORK / k, 1.0)
        ink = ndi.binary_dilation(ndi.zoom((gray < 170).astype(np.float32), f, order=1) > 0.2).astype(np.float32)
        for turn in turns:
            q = _turned(lines, turn) * k
            low = q.min(0)
            p = np.unique(np.round((q - low) * f).astype(int), axis=0)
            size = p.max(0) + 1
            if min(size) < 12 or size[1] > ink.shape[0] or size[0] > ink.shape[1]:
                continue
            t = np.zeros(size[::-1], np.float32)
            t[p[:, 1], p[:, 0]] = 1
            hit = fftconvolve(ink, t[::-1, ::-1], "valid") / t.sum()
            i = np.unravel_index(int(hit.argmax()), hit.shape)
            if best is None or hit[i] > best.share + 0.002:
                best = Found(float(hit[i]), float(k), turn, np.array([i[1], i[0]]) / f - low)
        if best is not None and best.share > 0.985:
            break
    return best


def check_ring(solid, gray: np.ndarray, mm: float) -> list[ViewResult]:
    """A turned part, its axis along z, against the section and the end view found on the sheet; [] when neither is"""
    import cadquery as cq

    from core.analysis.view_ink import ink_of

    b = solid.BoundingBox()
    big = 2 * max(abs(v) for v in (b.xmin, b.xmax, b.ymin, b.ymax, b.zmin, b.zmax)) + 10
    half = solid.cut(cq.Solid.makeBox(2 * big, big, 2 * big, cq.Vector(-big, -big, -big)))  # the part in front of the cut
    ink = ink_of(gray)
    if ink is None:
        return []
    views, scales = [], [r / mm for r in RATIOS]
    for name, body, ways in (
        ("section", half, [((0, -1, 0), (1, 0, 0))]),
        ("end view", solid, [((0, 0, 1), (1, 0, 0)), ((0, 0, -1), (-1, 0, 0))]),
    ):
        got = []
        for toward, right in ways:
            edges = project(body, toward, right)
            found = find_view(gray, edges, scales, (0, 1, 2, 3) if name == "section" else (0,))
            if found is not None:
                got.append((found.share, len(got), found, edges))
                if found.share > 0.985:
                    break
        if not got:
            continue
        share, _, found, edges = max(got, key=lambda q: q[:2])
        if share < 0.9:
            continue
        scales = [found.k]  # the views of a sheet have one scale
        pts = found.place(np.concatenate(edges["visible"]))
        res = compare_view(name, edges, found.place, (*pts.min(0), *pts.max(0)), ink, found.k, 0.012)
        res.middle = tuple(found.place(np.zeros((1, 2)))[0])
        res.not_built, res.known, res.bold = [], 1.0, 1.0  # hatching and dimensions run through
        res.hidden, res.lost = 1.0, []  # most sheets leave hidden edges out of these views
        views.append(res)
    return views
