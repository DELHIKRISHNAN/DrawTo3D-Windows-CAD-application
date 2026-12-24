"""Belt grooves of a section built from their callouts (pitch, angle, Ø over a gauge ball, radii).

A groove is a few pixels wide on a scan, and its callouts say exactly what it is.  They are used only when the
drawn grooves have the same number, places and depth."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Polygon

from core.manual import _corner, _face
from core.models.recipe import ProfileSegment


@dataclass
class Row:
    count: int
    pitch: float
    ball: float
    over: float
    angle: float
    root: float  # radius at the bottom
    edge: float  # radius where a flank meets the outside
    span: tuple[float, float] = (0.0, 0.0)  # from where to where the grooves reach along the part

    def text(self) -> str:
        shape = f"{self.angle:g}°, R{self.root:g} at the bottom, Ø{self.over:g} over a ball Ø{self.ball:g}"
        return f"{self.count} grooves, pitch {self.pitch:g}, {shape}"


def exact_grooves(segments, texts: list[str], drawn: Polygon) -> tuple[list[ProfileSegment], Row] | None:
    """The outline with its grooves as printed, or None when the callouts are not complete or not what is drawn"""
    every = " | ".join(t.replace(",", ".") for t in texts).upper()
    pitch = re.search(r"\b(\d{1,2})\s?[X?]\s?(3\.56|2\.34|1\.60)", every)
    ball = re.search(r"OVER\s?Ø\s?(\d(?:\.\d+)?)", every)
    angle = re.search(r"\b(3\d|4[0-4])(?:\.0)?\s?°", every)
    if not (pitch and ball and angle):
        return None
    count, step, size, deg = int(pitch.group(1)) + 1, float(pitch.group(2)), float(ball.group(1)), float(angle.group(1))
    top = max(s.start[1] for s in segments)
    mid = (min(s.start[0] for s in segments) + max(s.start[0] for s in segments)) / 2
    half = math.radians(deg / 2)
    first = mid - (count - 1) * step / 2
    shift = mid - (drawn.bounds[0] + drawn.bounds[2]) / 2

    def height(z):
        cut = drawn.intersection(LineString([(z - shift, 0), (z - shift, top + 5)]))
        return cut.bounds[3] if not cut.is_empty else 0.0

    roots = [height(first + i * step) for i in range(count)]
    tips = [height(first + (i + 0.5) * step) for i in range(-1, count)]
    radii = sorted({float(v) for v in re.findall(r"R\s?([01]\.\d+)", every)})
    overs = {float(v) for v in re.findall(r"Ø\s?(\d{2,3}\.\d+)", every)}
    best = None
    for over in overs:
        if not 2 * top - size < over < 2 * top + 2 * size or abs(over - 2 * top) < 0.01:
            continue
        bottom = (over - size) / 2 - size / 2 / math.sin(half)
        for r in radii:
            miss = float(np.max(np.abs(np.array(roots) - (bottom + r / math.sin(half) - r))))
            if best is None or miss < best[0]:
                best = (miss, over, bottom, r)
    if best is None or best[0] > 0.12 or max(top - t for t in tips) > 0.25:
        return None
    _, over, bottom, root = best
    wide = (top - bottom) * math.tan(half)
    land = step - 2 * wide
    if land <= 0:
        return None
    said = re.search(rf"\b{count - 1}\s?[X?]\s?R\s?(0\.\d+)", every)
    edge = float(said.group(1)) if said else min(radii)
    if 2 * edge * math.tan((math.pi / 2 - half) / 2) > land:
        return None
    row = Row(count, step, size, over, deg, root, edge, (first - wide - edge, first + (count - 1) * step + wide + edge))
    done = _replace(segments, row, first, bottom, wide, top)
    return (done, row) if done else None


def _replace(segments, g: Row, first: float, bottom: float, wide: float, top: float):
    n = len(segments)
    rims = [i for i, s in enumerate(segments) if s.kind == "line" and abs(s.start[1] - top) < 1e-6 and abs(s.end[1] - top) < 1e-6]
    if len(rims) < 2:
        return None
    a = max(rims, key=lambda i: max(segments[i].start[0], segments[i].end[0]))
    b = min(rims, key=lambda i: min(segments[i].start[0], segments[i].end[0]))
    if segments[a].end[0] > segments[a].start[0]:  # the outline runs the other way round
        a, b = b, a
    sign = 1 if segments[a].end[0] > segments[a].start[0] else -1
    corners = []
    for i in range(g.count):
        z = first + i * g.pitch
        corners += [((z - wide, top), g.edge), ((z, bottom), g.root), ((z + wide, top), g.edge)]
    corners = corners[::sign]
    start, stop = segments[a].start, segments[b].end
    if (corners[0][0][0] - start[0]) * sign < 0.2 or (stop[0] - corners[-1][0][0]) * sign < 0.2:
        return None
    way = [(start, 0.0), *corners, (stop, 0.0)]
    out, at = [], start
    for (p, _), (q, r), (t, _) in zip(way, way[1:], way[2:], strict=False):
        s, m, e = _corner(p, q, t, r)
        out.append(ProfileSegment(kind="line", start=at, end=s, face=_face(at, s) if abs(at[1] - s[1]) > 1e-9 else "cylinder"))
        out.append(ProfileSegment(kind="arc", start=s, end=e, mid=m, radius=r, face="torus", note="fillet"))
        at = e
    out.append(ProfileSegment(kind="line", start=at, end=stop, face="cylinder"))
    keep = []
    i = (b + 1) % n
    while i != a:
        keep.append(segments[i])
        i = (i + 1) % n
    return out + keep
