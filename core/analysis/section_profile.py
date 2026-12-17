"""Family A from a dimensioned drawing: section view -> dimension-driven half profile.

Steps
1. Find the section view ("SECT A-A") and its outline (heaviest stroke width).
2. Find the axis: the radial extent of the section equals the largest Ø dimension.
3. Polygonise the outline on one side of the axis; the material profile is the region
   that does not touch the axis (projected silhouette lines always run across it).
4. Split the profile into main lines and corner treatments (chamfer / fillet), and
   collect the axial (z) and radial (r) levels of the main lines.
5. Bind dimensions to levels (Ø -> r level, linear -> pair of z levels, R -> fillets,
   N X c X 45° -> chamfers) and solve the levels by weighted least squares:
   dimensions are hard constraints, measured geometry fills what is undimensioned.
   Each dimension is built at the middle of its tolerance band.
6. Rebuild the profile from the solved levels and re-apply the corner treatments.

Nothing is guessed silently: every undimensioned value, MIN/MAX build choice,
geometry-vs-dimension disagreement and unused dimension is written to ``notes``.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import polygonize, unary_union

from core.analysis.dim_parse import DimCandidate, collect_dimensions
from core.models.dimension import DimKind
from core.models.drawing import Page
from core.models.recipe import ProfileSegment, RevolvedPart, ScaleReference

log = logging.getLogger(__name__)

LABEL_RE = re.compile(r"^\s*SECT(?:ION)?\.?\s+([A-Z]{1,2})\s*-\s*\1\s*$", re.I)
SCALE_RE = re.compile(r"SCALE\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", re.I)


class SectionError(RuntimeError):
    pass


@dataclass
class Corner:
    kind: str  # sharp | chamfer | fillet
    size: float = 0.0  # chamfer leg or fillet radius (mm, measured then solved)
    measured: float = 0.0


@dataclass
class MainLine:
    orient: str  # axial (constant r) | radial (constant z) | slanted
    p0: tuple[float, float]  # (z, r) measured
    p1: tuple[float, float]
    level: int = -1  # index into z or r level table


@dataclass
class SectionResult:
    part: RevolvedPart
    dims: list[DimCandidate]
    used: dict[int, str] = field(default_factory=dict)  # dim index -> what it drove
    view_bbox: tuple[float, float, float, float] = (0, 0, 0, 0)
    scale: float = 1.0


# ----------------------------------------------------------------------------- view
def _flatten(seg) -> list[tuple[float, float]]:
    return [tuple(p) for p in seg.points]


def _outline_width(page: Page) -> float:
    by_w: dict[float, float] = {}
    for s in page.segments:
        pts = s.points
        L = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
        by_w[round(s.width, 2)] = by_w.get(round(s.width, 2), 0) + L
    total = sum(by_w.values())
    heavy = [w for w, L in by_w.items() if L > min(150.0, max(40.0, 0.05 * total))]
    if not heavy:
        raise SectionError("No outline stroke width found.")
    return max(heavy)


def _clusters(segs, gap: float = 1.5):
    boxes = [
        (min(p[0] for p in s.points), min(p[1] for p in s.points), max(p[0] for p in s.points), max(p[1] for p in s.points))
        for s in segs
    ]
    parent = list(range(len(segs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(segs)), key=lambda i: boxes[i][0])
    for a_i, a in enumerate(order):
        for b in order[a_i + 1 :]:
            if boxes[b][0] > boxes[a][2] + gap:
                break
            A, B = boxes[a], boxes[b]
            if A[0] - gap <= B[2] and B[0] - gap <= A[2] and A[1] - gap <= B[3] and B[1] - gap <= A[3]:
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in range(len(segs)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idx in groups.values():
        bb = (
            min(boxes[i][0] for i in idx),
            min(boxes[i][1] for i in idx),
            max(boxes[i][2] for i in idx),
            max(boxes[i][3] for i in idx),
        )
        out.append(([segs[i] for i in idx], bb))
    return out


def view_boxes(page: Page) -> list[tuple[float, float, float, float]]:
    """Bounding boxes of the drawing views (clusters of outline-weight strokes)."""
    w = _outline_width(page)
    heavy = [s for s in page.segments if abs(s.width - w) < 0.02 and len(s.points) >= 2]
    out = []
    for segs, bb in _clusters(heavy):
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        if len(segs) >= 4 and max(bw, bh) > 15 and bw < 0.8 * page.width_mm and bh < 0.8 * page.height_mm:
            out.append(bb)
    return out


def drawing_dimensions(page: Page, exclude_boxes=None) -> list[DimCandidate]:
    """Dimensions that belong to a view (tables, notes and the title block are far from every view)."""
    dims = collect_dimensions(page, exclude_boxes)
    try:
        views = view_boxes(page)
    except SectionError:
        return dims
    if not views:
        return dims
    reach = max(40.0, 0.075 * page.width_mm)
    return [d for d in dims if any(_box_gap(d.bbox, v) <= reach for v in views)]


def _box_gap(a, b) -> float:
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return math.hypot(dx, dy)


def find_section_view(page: Page, sheet_scale: float = 1.0):
    labels = [t for t in page.texts if LABEL_RE.match(t.text)]
    if not labels:
        raise SectionError("No section view label (e.g. 'SECT A-A') found.")
    w = _outline_width(page)
    heavy = [s for s in page.segments if abs(s.width - w) < 0.02 and len(s.points) >= 2]
    clusters = [c for c in _clusters(heavy) if (c[1][2] - c[1][0]) * (c[1][3] - c[1][1]) > 25]
    best = None
    for lab in labels:
        for segs, bb in clusters:
            if not (bb[0] - 5 <= lab.cx <= bb[2] + 5) or bb[3] > lab.bbox[1] + 1:
                continue
            gap = lab.bbox[1] - bb[3]
            if gap < 80 and (best is None or gap < best[0]):
                best = (gap, lab, segs, bb)
    if best is None:
        raise SectionError("Could not find the outline belonging to the section label.")
    _, lab, segs, bb = best
    scale = sheet_scale
    for t in page.texts:
        m = SCALE_RE.search(t.text)
        if m and abs(t.cx - lab.cx) < 30 and 0 < t.cy - lab.cy < 12:
            scale = float(m.group(1)) / float(m.group(2))
    return lab, segs, bb, scale


# ----------------------------------------------------------------------------- profile
def _circle_fit(pts: np.ndarray):
    A = np.c_[2 * pts, np.ones(len(pts))]
    b = (pts**2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    return c, float(np.sqrt(sol[2] + c @ c))


def _profile_polygon(segs, axis_is_horizontal: bool, axis_pos: float, centre: float, scale: float) -> Polygon:
    """Material region on the r>0 side, in (z, r) mm."""
    lines = []
    for s in segs:
        pts = _flatten(s)
        zr = [
            (
                ((x - centre) / scale, (axis_pos - y) / scale)
                if axis_is_horizontal
                else ((axis_pos - y) / scale, (x - centre) / scale)
            )
            for x, y in pts
        ]
        if axis_is_horizontal:
            zr = [((x - centre) / scale, (axis_pos - y) / scale) for x, y in pts]
        else:
            zr = [((centre - y) / scale, (x - axis_pos) / scale) for x, y in pts]
        if len(zr) >= 2:
            lines.append(LineString(zr))
    allz = [p[0] for ln in lines for p in ln.coords]
    lo, hi = min(allz) - 1, max(allz) + 1
    upper = Polygon([(lo, 0), (hi, 0), (hi, 1e4), (lo, 1e4)])
    clipped = [ln.intersection(upper) for ln in lines]
    pieces = []
    for g in clipped:
        if g.is_empty:
            continue
        pieces.extend(list(g.geoms) if hasattr(g, "geoms") else [g])
    pieces = [p for p in pieces if p.geom_type == "LineString" and p.length > 1e-6]
    pieces.append(LineString([(lo, 0), (hi, 0)]))
    noded = unary_union(MultiLineString(pieces))
    polys = [p for p in polygonize(noded) if p.area > 1e-3]
    mats = [p for p in polys if p.bounds[1] > 1e-3]
    if not mats:
        raise SectionError("No closed section region found off the axis.")
    mats.sort(key=lambda p: -p.area)
    return mats[0], [p for p in mats[1:] if p.area > 0.05 * mats[0].area]


def _split_profile(poly: Polygon, scale: float):
    """Exterior ring -> list of ('line', p0, p1) / ('arc', pts) primitives, CCW."""
    ring = poly.exterior
    if not ring.is_ccw:
        ring = LineString(list(ring.coords)[::-1])
    pts = np.array(ring.coords)[:-1]
    # drop collinear points
    keep = []
    n = len(pts)
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        u, v = b - a, c - b
        cross = abs(u[0] * v[1] - u[1] * v[0]) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12)
        if cross > 2e-3:
            keep.append(b)
    pts = np.array(keep)
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    lens = [np.linalg.norm(b - a) for a, b in edges]
    turn = []
    for i in range(n):
        u = edges[i - 1][1] - edges[i - 1][0]
        v = edges[i][1] - edges[i][0]
        turn.append(math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)))
    # arc chains: runs of short edges with small same-sign turns between them
    short = 1.2 / scale + 0.6
    in_arc = [False] * n
    for i in range(n):
        j = (i + 1) % n
        if lens[i] < short and lens[j] < short and 0.5 < abs(turn[j]) < 35 and 0.4 < lens[i] / lens[j] < 2.5:
            in_arc[i] = in_arc[j] = True
    # rotate so we start at a non-arc edge
    start = next((i for i in range(n) if not in_arc[i]), 0)
    order = [(start + k) % n for k in range(n)]
    prims = []
    k = 0
    while k < n:
        i = order[k]
        if in_arc[i]:
            run = [i]
            while (
                k + 1 < n
                and in_arc[order[k + 1]]
                and 0.5 < abs(turn[order[k + 1]]) < 35
                and 0.4 < lens[order[k]] / lens[order[k + 1]] < 2.5
            ):
                k += 1
                run.append(order[k])
            arc_pts = np.array([edges[run[0]][0]] + [edges[r][1] for r in run])
            prims.append(("arc", arc_pts))
        else:
            prims.append(("line", edges[i][0], edges[i][1]))
        k += 1
    return prims


def _orient(p0, p1, tol_deg=0.5):
    d = np.subtract(p1, p0)
    ang = abs(math.degrees(math.atan2(d[1], d[0]))) % 180
    if ang < tol_deg or ang > 180 - tol_deg:
        return "axial"
    if abs(ang - 90) < tol_deg:
        return "radial"
    return "slanted"


# ----------------------------------------------------------------------------- main
def section_to_part(page: Page, sheet_scale: float = 1.0, exclude_boxes=None, material: str | None = None) -> SectionResult:
    lab, segs, bb, scale = find_section_view(page, sheet_scale)
    dims = drawing_dimensions(page, exclude_boxes)
    notes: list[str] = []
    info: list[str] = []
    used: dict[int, str] = {}

    dia = [d for d in dims if d.parsed.kind == DimKind.DIAMETER and not d.parsed.is_reference]
    if not dia:
        raise SectionError("No Ø dimension found; cannot tell the axis of the section.")
    max_d = max(d.parsed.value for d in dia)
    w, h = (bb[2] - bb[0]) / scale, (bb[3] - bb[1]) / scale
    if abs(h - max_d) <= 0.03 * max_d and abs(w - max_d) > 0.03 * max_d:
        horiz = True
    elif abs(w - max_d) <= 0.03 * max_d and abs(h - max_d) > 0.03 * max_d:
        horiz = False
    else:
        horiz = abs(h - max_d) <= abs(w - max_d)
        notes.append("Axis direction was ambiguous from the section extents; check the axis.")
    axis_pos = (bb[1] + bb[3]) / 2 if horiz else (bb[0] + bb[2]) / 2
    centre = (bb[0] + bb[2]) / 2 if horiz else (bb[1] + bb[3]) / 2
    info.append(f"Section '{lab.text.strip()}' at scale {scale:g}:1, axis {'horizontal' if horiz else 'vertical'} on the sheet.")

    poly, others = _profile_polygon(segs, horiz, axis_pos, centre, scale)
    if others:
        notes.append(f"{len(others)} further closed region(s) in the section were ignored; check the profile.")
    prims = _split_profile(poly, scale)

    # main lines and corner treatments
    mains: list[MainLine] = []
    treat_after: list[Corner] = []  # treatment between mains[i] and mains[i+1]
    pending = Corner("sharp")
    cham_max = 1.5
    for p in prims:
        if p[0] == "line":
            o = _orient(p[1], p[2])
            L = float(np.linalg.norm(np.subtract(p[2], p[1])))
            if o == "slanted" and L < cham_max * 1.5 and mains:
                d = np.abs(np.subtract(p[2], p[1]))
                pending = Corner("chamfer", measured=float(min(d)) if abs(d[0] - d[1]) < 0.2 * L else L / math.sqrt(2))
                continue
            if mains:
                treat_after.append(pending)
            pending = Corner("sharp")
            mains.append(MainLine(o, tuple(p[1]), tuple(p[2])))
        else:
            c, r = _circle_fit(p[1])
            pending = Corner("fillet", measured=r)
    treat_after.append(pending)  # between last and first
    if len(mains) < 3:
        raise SectionError("Section profile has fewer than three main sides.")
    # Merge consecutive mains with the same orientation and level (split by noding).
    merged_m, merged_t = [mains[0]], []
    for m, t in zip(mains[1:], treat_after[:-1], strict=True):
        last = merged_m[-1]
        if t.kind == "sharp" and m.orient == last.orient != "slanted":
            merged_m[-1] = MainLine(last.orient, last.p0, m.p1)
        else:
            merged_t.append(t)
            merged_m.append(m)
    merged_t.append(treat_after[-1])
    mains, treat_after = merged_m, merged_t
    if any(m.orient == "slanted" for m in mains):
        notes.append("Profile has slanted (conical) sides; they are kept as measured between solved levels.")

    # level tables
    def level_index(table, value, tol=0.02):
        for i, v in enumerate(table):
            if abs(v[0] - value) < tol:
                v[1].append(value)
                return i
        table.append([value, [value]])
        return len(table) - 1

    zt, rt = [], []
    for m in mains:
        if m.orient == "axial":
            m.level = level_index(rt, (m.p0[1] + m.p1[1]) / 2)
        elif m.orient == "radial":
            m.level = level_index(zt, (m.p0[0] + m.p1[0]) / 2)
    zm = np.array([np.mean(v[1]) for v in zt])
    rm = np.array([np.mean(v[1]) for v in rt])

    # symmetry about a mid plane
    z_mid = (zm.min() + zm.max()) / 2
    sym_pairs = []
    for i in range(len(zm)):
        j = int(np.argmin(np.abs(zm - (2 * z_mid - zm[i]))))
        if abs(zm[j] - (2 * z_mid - zm[i])) < 0.05 and i < j:
            sym_pairs.append((i, j))
    symmetric = all(any(i in p for p in sym_pairs) or abs(zm[i] - z_mid) < 0.05 for i in range(len(zm)))

    # ---- bind dimensions
    # How accurately is the view drawn? Use the stacked-limit / Ø dimensions (high confidence)
    # to estimate it, then only bind other dimensions within a few times that error.
    loose = lambda v: max(0.35, 0.01 * v)  # noqa: E731
    errs = []
    for d in dims:
        pd = d.parsed
        if d.confidence >= 0.95 and pd.kind == DimKind.DIAMETER and len(rm):
            e = float(np.min(np.abs(rm - pd.value / 2)))
            if e < loose(pd.value):
                errs.append(e)
        elif d.confidence >= 0.95 and pd.kind == DimKind.LINEAR and len(zm) > 1:
            e = min(abs(abs(zm[j] - zm[i]) - pd.value) for i in range(len(zm)) for j in range(i + 1, len(zm)))
            if e < loose(pd.value):
                errs.append(e)
    accuracy = float(np.median(errs)) if errs else None
    if accuracy is None:
        tol_bind = loose
        notes.append("Could not estimate how accurately the view is drawn; dimensions bound with a loose tolerance.")
    else:
        tol_bind = lambda v: max(0.06, 4 * accuracy, 0.002 * v) if accuracy < 0.05 else loose(v)  # noqa: E731
        info.append(f"View drawn to within ~{accuracy:.3f} mm of its dimensions (median of {len(errs)}).")
    eqs_z: list[tuple[dict[int, float], float, float]] = []  # (coeffs, rhs, weight)
    eqs_r: list[tuple[dict[int, float], float, float]] = []
    HARD = 1e4
    r_taken: set[int] = set()
    for k, d in sorted(enumerate(dims), key=lambda kd: -kd[1].confidence):
        pd = d.parsed
        if pd.kind == DimKind.DIAMETER:
            r = pd.value / 2
            j = int(np.argmin(np.abs(rm - r))) if len(rm) else -1
            if j >= 0 and abs(rm[j] - r) < tol_bind(r) and j not in r_taken:
                if pd.is_reference:
                    used[k] = f"checks Ø of r-level {rm[j]:.3f}"
                    continue
                eqs_r.append(({j: 1.0}, r, HARD))
                r_taken.add(j)
                used[k] = f"Ø{pd.value:g} → cylinder r={r:g} (measured {rm[j]:.3f})"
    z_taken: set[tuple[int, int]] = set()
    for k, d in enumerate(dims):
        pd = d.parsed
        if pd.kind != DimKind.LINEAR or k in used:
            continue
        best = None
        cands = [(i, j, zm[j] - zm[i]) for i in range(len(zm)) for j in range(len(zm)) if zm[j] > zm[i]]
        cands += [(i, -1, abs(zm[i] - z_mid)) for i in range(len(zm))]  # to the mid plane
        for i, j, meas in cands:
            err = abs(meas - pd.value)
            if err < tol_bind(pd.value) and (best is None or err < best[0]):
                best = (err, i, j, meas)
        if best is None:
            continue
        _, i, j, meas = best
        if pd.is_reference or pd.is_basic and j == -1:
            used[k] = f"cross-check only: {pd.value:g} vs measured {meas:.3f}"
            continue
        if j == -1:
            notes.append(f"{d.raw}: measured from the symmetry plane; used as a check only.")
            used[k] = f"check: {pd.value:g} vs {meas:.3f}"
            continue
        if (i, j) in z_taken or (
            sym_pairs
            and any(
                (m_i, m_j) in z_taken
                for m_i, m_j in [
                    (next((b for a, b in sym_pairs if a == j), None), next((b for a, b in sym_pairs if a == i), None))
                ]
            )
        ):
            used[k] = f"duplicate of an applied dimension ({pd.value:g})"
            continue
        if pd.limit_kind:
            notes.append(
                f"{d.raw}: built at {pd.value:g} (the stated {pd.limit_kind} value; "
                f"matches the drawn {meas:.3f}). Please confirm."
            )
        z_taken.add((i, j))
        eqs_z.append(({j: 1.0, i: -1.0}, pd.value, HARD))
        used[k] = f"{d.raw} → axial distance {pd.value:g} (measured {meas:.3f})"
    for i, j in sym_pairs:
        eqs_z.append(({i: 1.0, j: 1.0}, 0.0, HARD))  # mid plane at z = 0
    if not sym_pairs:
        eqs_z.append(({int(np.argmin(zm)): 1.0}, float(zm.min()), HARD))

    def solve(n, meas, eqs):
        rows, rhs = [], []
        for co, b, wgt in eqs:
            row = np.zeros(n)
            for idx, c in co.items():
                row[idx] = c
            rows.append(row * wgt)
            rhs.append(b * wgt)
        for i in range(n):
            row = np.zeros(n)
            row[i] = 1.0
            rows.append(row)
            rhs.append(meas[i])
        sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        return sol

    zs = solve(len(zm), zm - (z_mid if sym_pairs else 0), eqs_z)
    rs = solve(len(rm), rm, eqs_r)
    # undimensioned levels: keep measured value (rounded to the drawing's 0.01 mm), say so
    dimmed_z = set()
    for co, _, _ in eqs_z:
        if list(co.values()) == [1.0, -1.0]:
            dimmed_z.update(co)
    for i, j in sym_pairs:
        if i in dimmed_z or j in dimmed_z:
            dimmed_z.update((i, j))
    for i in range(len(zs)):
        if i not in dimmed_z:
            zs[i] = round(zs[i], 2)
            notes.append(
                f"Plane at z={zs[i]:+.3f} is not dimensioned; taken from the drawing geometry at {scale:g}:1. Please confirm."
            )
    for j in range(len(rs)):
        if j not in r_taken:
            rs[j] = round(rs[j], 2)
            notes.append(
                f"Cylinder Ø{2 * rs[j]:.3f} is not dimensioned; taken from the drawing geometry at {scale:g}:1. Please confirm."
            )

    # corner treatments from R / chamfer callouts
    fillets = [t for t in treat_after if t.kind == "fillet"]
    chams = [t for t in treat_after if t.kind == "chamfer"]

    def plausible(pd, group):
        meas = float(np.mean([t.measured for t in group]))
        return meas > 0 and 0.5 <= pd.value / meas <= 2.0

    def pick(kind, group):
        cands = [
            (k, d) for k, d in enumerate(dims) if d.parsed.kind == kind and k not in used and group and plausible(d.parsed, group)
        ]
        if not cands:
            return None
        meas = float(np.mean([t.measured for t in group]))
        cands.sort(key=lambda kd: (kd[1].parsed.multiplier not in (len(group), 2 * len(group)), abs(kd[1].parsed.value - meas)))
        return cands[0][0]

    chosen = {pick(DimKind.RADIUS, fillets), pick(DimKind.CHAMFER, chams)} - {None}
    for k, d in enumerate(dims):
        pd = d.parsed
        if k not in chosen:
            continue
        if pd.kind == DimKind.RADIUS and fillets and k not in used:
            per_side = len(fillets)
            mult = pd.multiplier
            ok = mult in (per_side, 2 * per_side) or mult == 1
            for t in fillets:
                t.size = pd.value
            used[k] = f"{d.raw} → {len(fillets)} fillet(s) R{pd.value:g} (drawn R{np.mean([t.measured for t in fillets]):.2f})"
            if not ok:
                notes.append(f"{d.raw}: callout count {mult} does not match {per_side} fillets found in the profile.")
            if pd.limit_kind:
                notes.append(f"{d.raw}: built at R{pd.value:g} (the stated {pd.limit_kind} value). Please confirm.")
            if abs(np.mean([t.measured for t in fillets]) - pd.value) > 0.25:
                notes.append(
                    f"Fillets are drawn at about R{np.mean([t.measured for t in fillets]):.2f} "
                    f"but the callout says R{pd.value:g}; the callout was used."
                )
        if pd.kind == DimKind.CHAMFER and chams and k not in used:
            for t in chams:
                t.size = pd.value
            used[k] = f"{d.raw} → {len(chams)} chamfer(s) {pd.value:g}×{pd.angle_deg:g}°"
            if pd.multiplier not in (len(chams), 1):
                notes.append(f"{d.raw}: callout count {pd.multiplier} vs {len(chams)} chamfers found in the profile.")
            if pd.limit_kind:
                notes.append(f"{d.raw}: built at {pd.value:g} (the stated {pd.limit_kind} value). Please confirm.")
    for t in treat_after:
        if t.kind != "sharp" and t.size == 0:
            t.size = round(t.measured, 2)
            notes.append(f"A {t.kind} of {t.size:g} mm has no callout; size measured from the drawing.")

    for k, d in enumerate(dims):
        if k not in used:
            pd = d.parsed
            why = (
                "basic dimension to a point that is not a profile corner" if pd.is_basic else "no matching feature in the section"
            )
            if pd.limit_kind == "MIN" and "THICK" in pd.words:
                webs = [abs(zs[a] - zs[b]) for a in range(len(zs)) for b in range(a + 1, len(zs))]
                thin = min(webs) if webs else float("nan")
                used[k] = f"check: thinnest axial wall {thin:.3f} ≥ {pd.value:g} → {'OK' if thin >= pd.value - 1e-6 else 'FAIL'}"
                continue
            notes.append(f"{d.raw}: not used ({why}).")

    # ---- rebuild corners
    def corner(a: MainLine, b: MainLine):
        p = _line_of(a, zs, rs)
        q = _line_of(b, zs, rs)
        return _intersect(p, q)

    pts = [corner(mains[i - 1], mains[i]) for i in range(len(mains))]  # start corner of mains[i]
    segs_out: list[ProfileSegment] = []
    n = len(mains)
    # corner i sits at the start of mains[i]; its treatment is treat_after[i-1]
    trims = []
    for i in range(n):
        t = treat_after[i - 1]
        P = np.array(pts[i])
        A = np.array(pts[i - 1])  # previous corner
        B = np.array(pts[(i + 1) % n])  # next corner
        a = (A - P) / np.linalg.norm(A - P)
        b = (B - P) / np.linalg.norm(B - P)
        theta = math.acos(max(-1, min(1, float(a @ b))))
        if t.kind == "sharp":
            trims.append((P, P, None))
        elif t.kind == "chamfer":
            trims.append((P + a * t.size, P + b * t.size, None))
        else:
            dist = t.size / math.tan(theta / 2)
            bis = (a + b) / np.linalg.norm(a + b)
            c = P + bis * t.size / math.sin(theta / 2)
            mid = c + (P - c) / np.linalg.norm(P - c) * t.size
            trims.append((P + a * dist, P + b * dist, (c, mid, t.size)))
    for i in range(n):
        T_in, T_out, arc = trims[i]
        if arc is None:
            if np.linalg.norm(T_out - T_in) > 1e-9:
                segs_out.append(ProfileSegment(kind="line", start=_t(T_in), end=_t(T_out), face="cone", note="chamfer"))
        else:
            c, mid, rr = arc
            segs_out.append(
                ProfileSegment(
                    kind="arc",
                    start=_t(T_in),
                    end=_t(T_out),
                    mid=_t(mid),
                    center=_t(c),
                    radius=float(rr),
                    face="torus",
                    note="fillet",
                )
            )
        nxt_in = trims[(i + 1) % n][0]
        m = mains[i]
        face = {"axial": "cylinder", "radial": "plane", "slanted": "cone"}[m.orient]
        segs_out.append(ProfileSegment(kind="line", start=_t(T_out), end=_t(nxt_in), face=face))
    # remove zero-length and close exactly
    segs_out = [s for s in segs_out if math.dist(s.start, s.end) > 1e-9]
    for k in range(len(segs_out)):
        nxt = segs_out[(k + 1) % len(segs_out)]
        segs_out[k] = segs_out[k].model_copy(update={"end": nxt.start})

    part = RevolvedPart(
        segments=segs_out,
        scale=ScaleReference(kind="drawing_scale", value_mm=scale, drawing_units_per_mm=scale),
        symmetric=bool(sym_pairs) and symmetric,
        source=f"section view {lab.text.strip()}",
        notes=notes,
        info=info,
    )
    return SectionResult(part=part, dims=dims, used=used, view_bbox=bb, scale=scale)


def _t(p) -> tuple[float, float]:
    return (round(float(p[0]), 9), round(float(p[1]), 9))


def _line_of(m: MainLine, zs, rs):
    """Infinite line (point, direction) of a main side in solved coordinates."""
    if m.orient == "axial":
        return np.array([0.0, rs[m.level]]), np.array([1.0, 0.0])
    if m.orient == "radial":
        return np.array([zs[m.level], 0.0]), np.array([0.0, 1.0])
    p0, p1 = np.array(m.p0), np.array(m.p1)
    return p0, (p1 - p0) / np.linalg.norm(p1 - p0)


def _intersect(L1, L2):
    (p, u), (q, v) = L1, L2
    M = np.array([u, -v]).T
    if abs(np.linalg.det(M)) < 1e-12:
        raise SectionError("Two consecutive profile sides are parallel; cannot form a corner.")
    s, _ = np.linalg.solve(M, q - p)
    return p + s * u
