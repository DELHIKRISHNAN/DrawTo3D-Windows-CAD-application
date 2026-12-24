"""Rings and grooved belt pulleys of a coarse or worn scan, built from the sizes printed on the sheet.

The scan is too coarse to follow the outline, but its circles and long lines are clear.  A printed size is used only
when the drawing agrees: the circles of the round view and the ends of the side view have to stand in the same
proportion as the printed diameters and length.  Grooves are built from their callouts (pitch, angle, ball size).
"""

from __future__ import annotations

import logging
import math
import re

import numpy as np

from core.analysis.circles import find_circles
from core.analysis.end_views import Suggestion
from core.manual import Grooves, InputError, PartInput, check
from core.models.drawing import Page

log = logging.getLogger(__name__)

NEAR, CLOSE = 0.02, 0.012  # a circle, and a length, may be off by this share on a scan


def read_ring(page: Page) -> Suggestion | None:
    from core.importers.grey_look import sizes_in, words_of

    if not page.scanned:
        return None
    groups = [g for g in find_circles(page) if len(g[2]) >= 2 and g[2][0] > 8]
    if not groups:
        return None
    texts = [t.text for t in page.texts] + words_of(page)
    marked = {v for v in sizes_in([m for t in texts for m in re.findall(r"Ø\s?\d+[. ]?\d*", t)]) if v > 8}
    numbers = {v for v in sizes_in(texts) if v > 3 and (v != int(v) or v < 200)}
    # "83" beside "Ø83.60" is the same number read without its end
    cut_off = {float(int(v)) for v in marked if v != int(v)}
    marked, numbers = marked - cut_off, numbers - cut_off
    best = None
    for x, y, radii in groups:
        for outer, bore, k, sure in _diameters(radii, marked, numbers):
            for turned in (False, True):
                got = _side_view(page, (x, y), radii[0], bore * k / 2, k, numbers, turned)
                if got and (best is None or sure + got[0] > best[0]):
                    best = (sure + got[0], outer, bore, k, got[1], got[2], radii)
    if best is None:
        return None
    _, outer, bore, k, length, printed, radii = best
    part = PartInput(outside=[(outer, length)], inside=[(bore, length)])
    _details(part, texts)
    try:
        check(part)
    except InputError as exc:
        log.debug("No ring: %s", exc)
        return None

    def why(v, seen):
        return f"measured {seen:.2f}, " + (f"{v:g} is on the sheet" if _printed(v, numbers) else "no such number was read")

    return Suggestion(
        part,
        [f"Ø {why(outer, 2 * radii[0] / k)}; length {why(length, printed)}"],
        [f"Ø {why(bore, bore if len(radii) < 2 else min((2 * r / k for r in radii), key=lambda d: abs(d - bore)))}"],
        [],
        best[0],
    )


def _printed(v: float, numbers) -> bool:
    return any(abs(v - n) < 1e-6 for n in numbers)


def _diameters(radii, marked, numbers):
    """[(outside Ø, bore Ø, scale, points)]: two circles in the proportion of two printed sizes, or one printed
    Ø and circles that are round numbers at the same scale."""
    out = []
    whole = {float(v) for v in numbers if v > 8}
    big = 2 * radii[0]
    for r in radii[1:]:
        for outer in whole:
            for bore in whole:
                off = abs((big / outer) / (2 * r / bore) - 1)
                if bore < outer and off < NEAR and (outer in marked or bore in marked):
                    k = math.sqrt((big / outer) * (2 * r / bore))
                    points = 2.0 * (outer in marked) + 2.0 * (bore in marked) + (1 - off / NEAR)
                    # the bore is the smallest circle but for the rims beside it
                    out.append((outer, bore, k, points - 0.5 * sum(q < 0.94 * r for q in radii)))
    if not out and len(radii) >= 3:  # one printed Ø is enough when all circles are round numbers beside it
        for r in radii:
            for v in whole:
                k = 2 * r / v
                sizes = [2 * q / k for q in radii]
                if all(abs(2 * d - round(2 * d)) < 0.06 for d in sizes):
                    out.append((round(2 * sizes[0]) / 2, round(2 * sizes[-1]) / 2, k, 1.5 + (r in (radii[0], radii[-1]))))
    return sorted(out, key=lambda o: -o[3])[:12]


def _side_view(page: Page, centre, big: float, small: float, k: float, numbers, turned: bool):
    """(points, length, length as measured) of the view beside the round one, as high as it is and with its bore."""
    x, y = centre[::-1] if turned else centre
    a, b = [], []
    for s in page.segments:
        p = np.asarray(s.points, float)
        p = p[:, ::-1] if turned else p
        a.append(p[:-1])
        b.append(p[1:])
    a, b = np.vstack(a), np.vstack(b)
    d = np.abs(b - a)
    beside = (np.minimum(a[:, 0], b[:, 0]) > x + big) | (np.maximum(a[:, 0], b[:, 0]) < x - big)
    beside &= np.abs((a[:, 1] + b[:, 1]) / 2 - y) < 2 * big
    # a scan may be tilted by a degree or two
    level = beside & (d[:, 1] < 0.03 * d[:, 0] + 0.1) & (d[:, 0] > 0.8)
    upright = beside & (d[:, 0] < 0.03 * d[:, 1] + 0.1) & (d[:, 1] > 0.8)
    row = (a[level, 1] + b[level, 1]) / 2
    run = np.sort(np.c_[a[level, 0], b[level, 0]], axis=1)
    best = None
    for axis in _axes(row, run, small, y, 0.7 * big):
        got = _between(axis, row, run, a[upright], b[upright], big, small, k, numbers)
        if got:
            got = (got[0] - 5 * abs(axis - y) / big, *got[1:])
            if best is None or got[0] > best[0]:
                best = got
    return best


def _axes(row, run, small: float, y: float, reach: float) -> list[float]:
    """Heights midway between two long lines that are one bore apart: the round view need not stand level with it"""
    n = run[:, 1] - run[:, 0]
    long = n > 0.15 * small
    rows, size = row[long], n[long]
    out: dict[float, float] = {y: 1e9}
    for i in np.argsort(-size)[:60]:
        for s in (-1, 1):
            near = np.abs(rows - (rows[i] + s * 2 * small)) < 0.35 + 0.02 * small
            if near.any():
                at = round(float(rows[i] + rows[near][np.argmax(size[near])]) / 2, 1)
                if abs(at - y) < reach:
                    out[at] = max(out.get(at, 0), float(size[i] + size[near].max()))
    return sorted(out, key=lambda q: -out[q])[:16]


def _between(y: float, row, run, a, b, big: float, small: float, k: float, numbers):
    lean = 0.35 + 0.02 * big  # a tilted view, and grooves whose tips are a little lower than the rims
    lines = {q: run[np.abs(row - y - q) < lean] for q in (-big, big, -small, small)}
    d = np.abs(b - a)
    ok = np.abs((a[:, 1] + b[:, 1]) / 2 - y) < big + 1
    if not ok.any():
        return None
    xs, size = (a[ok, 0] + b[ok, 0]) / 2, d[ok, 1]
    order = np.argsort(xs)
    xs, size = xs[order], size[order]
    faces = []
    for start in np.r_[0, np.flatnonzero(np.diff(xs) > 0.3) + 1]:
        near = (xs >= xs[start]) & (xs < xs[start] + 0.8)
        if size[near].sum() > 0.5 * big:
            faces.append((float(np.average(xs[near], weights=size[near])), float(size[near].sum())))
    best = None
    for i, (p, m) in enumerate(faces):
        for q, n in faces[i + 1 :]:
            if q - p < 2 or q - p > 8 * big:
                continue
            hole = min(_share(lines[-small], p, q), _share(lines[small], p, q))
            if hole < 0.5:
                continue
            rim = min(_share(lines[-big], p, q), _share(lines[big], p, q))
            if rim < 0.12:
                continue
            length = (q - p) / k
            hit = [v for v in numbers if abs(v / length - 1) < CLOSE and v > 3]
            points = 2 * hole + 2 * rim + min(m, n, 2 * big) / (2 * big)
            if hit:
                v = min(hit, key=lambda v: abs(v - length) - 0.3 * (v != int(v)))
                points += 3 + _printed(v / 2, numbers) if v != int(v) else 0.1  # whole numbers are everywhere
            else:
                v = length
            if best is None or points > best[0]:
                best = (points, v, length, (p, q))
    if best and not _printed(best[1], numbers):  # the lines at the rims of chamfers stand just inside the end faces
        lo, hi = best[3]
        reach = 0.05 * (hi - lo)
        lo, hi = min(f for f, _ in faces if f > lo - reach), max(f for f, _ in faces if f < hi + reach)
        length = (hi - lo) / k
        half = round(2 * length) / 2
        best = (best[0], half if abs(half - length) < 0.003 * length else round(length, 1), length)
    return best and best[:3]


def _share(spans, lo: float, hi: float) -> float:
    grid = np.linspace(lo, hi, 60)
    return (
        float(np.mean([bool(((spans[:, 0] - 0.2 <= g) & (g <= spans[:, 1] + 0.2)).any()) for g in grid])) if len(spans) else 0.0
    )


def _details(part: PartInput, texts: list[str]) -> None:
    """Grooves, the lead of the bore and broken edges, each only when its callout was read in full."""
    every = " | ".join(t.replace(",", ".") for t in texts)
    pitch = re.search(r"(\d{1,2})[X?]\s?(3\.56|2\.34|1\.60)", every)
    ball = re.search(r"OVER Ø\s?(\d(?:\.\d+)?)", every)
    outer, length = part.outside[0]
    if pitch and ball:
        size = float(ball.group(1))
        over = [float(v) for v in re.findall(r"Ø\s?(\d{2,3}\.\d+)", every)]
        over = [v for v in over if outer - size < v < outer + size and v != outer]
        angle = 40.0 if re.search(r"\b40(?:\.0)?\s?°?", every) else None
        radius = re.search(r"\d{1,2}[X?]R(0\.\d+)", every)
        n = int(pitch.group(1)) + 1  # so many pitches lie between the first and the last groove
        if over and angle and radius and n * float(pitch.group(2)) < length:
            most = max(set(over), key=over.count)
            part.grooves = Grooves(n, float(pitch.group(2)), size, most, angle, float(radius.group(1)))
    lead = re.search(r"2[X?](\d)[. ](\d{1,2})\b(?!°)", every)
    slope = re.search(r"2[X?](15|20|30|45)(?:°|0\b|\.0|\b)", every)
    if lead and slope:
        part.lead = (float(f"{lead.group(1)}.{lead.group(2)}"), float(slope.group(1)))
    general = re.search(r"CHAMFER\s?(0\.5|1\.0|1)\D?1?45", every)
    if general:
        c = float(general.group(1))
        part.edges = {"left": ("chamfer", c), "right": ("chamfer", c)}
        part.lead = part.lead or (c, 45.0)
    elif part.grooves and re.search(r"4[X?]\s?R0", every) and re.search(r"R0[. ]5", every):
        part.edges = {"left": ("round", 0.5), "right": ("round", 0.5)}
    elif rim := re.search(r"\b2\s?[X?]\s?R\s?(0[. ]\d{1,2})\b", every):
        r = float(rim.group(1).replace(" ", "."))
        if not part.grooves and 0 < r < 0.2 * length:
            part.edges = {"left": ("round", r), "right": ("round", r)}
