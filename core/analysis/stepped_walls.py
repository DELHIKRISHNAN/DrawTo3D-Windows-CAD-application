"""Parts whose flange, body and bore each have a centre of their own, read from the round view and the hatched walls."""

from __future__ import annotations

import logging
import math

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from core.analysis import measured as ms
from core.analysis.circles import find_circles
from core.analysis.end_views import Suggestion
from core.manual import InputError, PartInput, check
from core.models.drawing import Page
from core.models.recipe import Cut

log = logging.getLogger(__name__)


def read_steps(page: Page, sheet_scale: float = 1.0) -> Suggestion | None:
    """A large and a smaller round step beside each other with a through bore, all drawn in one hatched section"""
    from core.analysis.section_profile import _materials
    from core.importers.grey_look import sizes_in, words_of

    if not page.scanned:
        return None
    circles = [(x, y, r[0]) for x, y, r in find_circles(page, least=2.5)]
    walls = [p for p in _materials(page) if p.area > 20]
    numbers = None
    for x0, y0, big in sorted(circles, key=lambda c: -c[2]):
        inner = [c for c in circles if 0.3 * big < c[2] < 0.9 * big and math.hypot(c[0] - x0, c[1] - y0) + c[2] < big + 0.5]
        inner = [c for c in inner if abs(c[0] - x0) < 0.4 and abs(c[1] - y0) > 0.5]  # its centre lies in the section plane
        beside = [w for w in walls if w.bounds[1] > y0 - big - 1.5 and w.bounds[3] < y0 + big + 1.5]
        for _, y1, small in inner:
            for right in (True, False):
                mine = [w for w in beside if (w.bounds[0] > x0 + big if right else w.bounds[2] < x0 - big)]
                runs = _runs(mine, (y0, big), (y1, small)) if mine else None
                if not runs:
                    continue
                if numbers is None:
                    seen = sizes_in([t.text for t in page.texts] + words_of(page))
                    numbers = [ms.Number(v, None, 1.0) for v in seen if v != int(v)]
                    numbers += [ms.Number(v, None, 0.25) for v in seen if v == int(v) and v < 200]
                got = _suggestion(runs, sheet_scale, numbers)
                if got:
                    return got
    return None


def _runs(walls, flange, body):
    """{"flange" | "body": (from, to, top, bottom)} and the bore between the walls"""
    whole = unary_union(walls)
    lo, _, hi, _ = whole.bounds
    seen: dict[str, list] = {"flange": [], "body": []}
    for x in np.arange(lo + 0.05, hi, 0.1):
        hit = whole.intersection(LineString([(x, -10), (x, 1e4)]))
        parts = [g.bounds for g in getattr(hit, "geoms", [hit]) if g.length > 0.3]
        if len(parts) < 2:
            continue
        parts.sort(key=lambda b: b[1])
        top, bottom = parts[0][1], parts[-1][3]
        gap = max(((a[3], b[1]) for a, b in zip(parts, parts[1:], strict=False)), key=lambda g: g[1] - g[0])
        on = {}
        for name, (y, r) in (("flange", flange), ("body", body)):
            on[name] = [abs(e - (y + s * r)) < 0.03 * r + 0.4 for e, s in ((top, -1), (bottom, 1))]
        # one edge is enough where a notch, or a field closed by dimension lines, hides the other one
        name = "body" if all(on["body"]) or (sum(on["body"]) == 1 and not all(on["flange"])) else "flange"
        if any(on[name]):
            y = (flange if name == "flange" else body)[0]
            if not all(on[name]):
                top, bottom = (top, 2 * y - top) if on[name][0] else (2 * y - bottom, bottom)
            seen[name].append((x, top, bottom, *gap))
    if min(len(v) for v in seen.values()) < 10:
        return None
    out = {}
    for name, rows in seen.items():
        a = np.array(rows)
        # single columns beside it belong to an undercut or a chamfer
        a = max(np.split(a, np.flatnonzero(np.diff(a[:, 0]) > 0.35) + 1), key=len)
        if len(a) < 10:
            return None
        out[name] = (a[0, 0] - 0.05, a[-1, 0] + 0.05, *np.median(a[:, 1:], axis=0))
    f, b = out["flange"], out["body"]
    if min(abs(f[0] - b[1]), abs(b[0] - f[1])) > 1.2:
        return None
    if abs(f[4] - b[4]) > 0.4 or abs(f[5] - b[5]) > 0.4 or f[5] - f[4] < 1.5:
        return None  # one bore runs through both
    return out


def _suggestion(runs, k: float, numbers) -> Suggestion | None:
    def size(v):
        v /= k
        n = ms.agreeing(v, numbers, 0.06 + 0.004 * v)
        return float(n.value if n else round(v, 1)), f"measured {v:.2f}" + (f", {n.value:g} is on the sheet" if n else "")

    f, b = runs["flange"], runs["body"]
    left = b[0] < f[0]
    low, high = min(f[0], b[0]), max(f[1], b[1])
    total, _ = size(high - low)
    long, why_long = size((f[0] - low) if left else (high - f[1]))
    if not 0 < long < total:
        return None
    big, why_big = size(f[3] - f[2])
    small, why_small = size(b[3] - b[2])
    bore, why_bore = size(np.mean([f[5], b[5]]) - np.mean([f[4], b[4]]))
    axis = (f[2] + f[3]) / 2
    off, why_off = size(abs(axis - (b[2] + b[3]) / 2))
    way = 1 if axis > (b[2] + b[3]) / 2 else -1
    apart = (b[2] + b[3]) / 2 - (f[4] + f[5] + b[4] + b[5]) / 4  # of the bore from the axis of the body
    step, why_step = size(abs(apart))
    at = round(way * off + (step if apart > 0 else -step), 3)
    part = PartInput(
        outside=[(big, round(total - long, 3))],
        cuts=[
            Cut(shape="boss", size=small, x=way * off, end="left" if left else "right", depth=long),
            Cut(shape="round", size=bore, x=at),
        ],
    )
    try:
        check(part)
    except InputError as exc:
        log.debug("Not suggested: %s", exc)
        return None
    return Suggestion(
        part,
        [f"Ø {why_big}; length from {total:g} over all"],
        [],
        [
            f"Ø {why_small}; length {why_long}; beside the axis {why_off}",
            f"Ø {why_bore}; through; {why_step} from the axis of the step. Notches, undercuts and broken edges are left out",
        ],
        10.0,
    )
