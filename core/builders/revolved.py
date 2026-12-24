"""Family A builder: revolve the recipe's closed half-profile 360° about Z.

Deterministic: the same recipe always gives the same solid.
"""

from __future__ import annotations

import logging
import math

import cadquery as cq

from core.models.recipe import Cut, RevolvedPart

log = logging.getLogger(__name__)


class BuildError(RuntimeError):
    pass


def build_revolved(part: RevolvedPart) -> cq.Solid:
    if part.cuts:
        return _cut(build_revolved(part.model_copy(update={"cuts": []})), part)
    if part.bore is None:
        return _revolve(part)
    solids = _revolve(part).cut(build_bore(part)).Solids()
    if len(solids) != 1 or not solids[0].isValid():
        raise BuildError("The off-centre bore does not leave one valid body.")
    return solids[0]


def _cut(solid: cq.Solid, part: RevolvedPart) -> cq.Solid:
    z0, z1 = (f(s.start[0] for s in part.segments) for f in (min, max))
    length, over = z1 - z0, 1.0
    low, high = z0, z1  # with the steps added at the ends
    for c in part.cuts:
        if c.shape == "boss":
            at, start = (z0 - c.depth, z0) if c.end == "left" else (z1, z1 + c.depth)
            low, high = min(low, at), max(high, start)
            solid = solid.fuse(cq.Workplane("XY", origin=(c.x, c.y, at)).circle(c.size / 2).extrude(start - at).val())
    for c in part.cuts:
        if c.shape == "boss":
            continue
        if c.shape == "flat":
            solid = solid.cut(_flat(c, z0, z1, max(s.start[1] for s in part.segments)))
            continue
        a, b = c.start, c.start + c.depth if c.depth else length
        a, b = (a - over if a < 1e-6 else a), (b + over if b > length - 1e-6 else b)  # cut clean through an end face
        a, b = (z0 + a, z0 + b) if c.end == "left" else (z1 - b, z1 - a)
        if not c.depth:
            a, b = min(a, low - over), max(b, high + over)
        wp = cq.Workplane("XY", origin=(c.x, c.y, a))
        wp = wp.circle(c.size / 2) if c.shape == "round" else wp.polygon(6, c.size / math.cos(math.pi / 6))
        solid = solid.cut(wp.extrude(b - a).val())
    solids = solid.clean().Solids()
    if len(solids) != 1 or not solids[0].isValid():
        raise BuildError("The holes cut the part into pieces." if len(solids) > 1 else "The holes leave no valid body.")
    return solids[0]


def _flat(c: Cut, z0: float, z1: float, radius: float) -> cq.Solid:
    """What the milling cutter takes away: an outline across the flat, drawn along it"""
    away, over = radius + 5, 1.0
    way = [(c.size - c.bevel - (over if c.bevel else 0), -over)]  # (distance from the axis, depth from the end)
    way += [(c.size, c.bevel)] if c.bevel else []
    if c.relief:
        way += [(c.size, c.relief_depth), (c.size + c.relief, c.relief_depth), (c.size + c.relief, c.depth)]
    else:
        way.append((c.size, c.depth))
    way += [(away, c.depth), (away, -over)]
    up = c.end == "left"
    plane = cq.Plane(origin=(0, 0, z0 if up else z1), xDir=(c.x, c.y, 0), normal=(c.y, -c.x, 0) if up else (-c.y, c.x, 0))
    side = 1 if plane.toWorldCoords((0, 1)).z > plane.origin.z else -1
    inward = 1 if up else -1
    points = [(s, t * side * inward) for s, t in way]
    return cq.Workplane(plane).polyline(points).close().extrude(away, both=True).val()


def build_bore(part: RevolvedPart) -> cq.Solid:
    return _revolve(part.bore).translate(cq.Vector(part.bore_offset, 0, 0))


def _revolve(part: RevolvedPart) -> cq.Solid:
    segs = part.segments
    if len(segs) < 3:
        raise BuildError("A revolved profile needs at least three sides.")
    for k, s in enumerate(segs):
        nxt = segs[(k + 1) % len(segs)]
        if abs(s.end[0] - nxt.start[0]) > 1e-6 or abs(s.end[1] - nxt.start[1]) > 1e-6:
            raise BuildError(f"Profile is not closed between side {k + 1} and {k + 2}.")
        if min(s.start[1], s.end[1]) < -1e-9:
            raise BuildError("Profile crosses the axis (negative radius).")

    # Sketch on XZ: local x = radius (global X), local y = axial (global Z).
    wp = cq.Workplane("XZ").moveTo(segs[0].start[1], segs[0].start[0])
    for k, s in enumerate(segs):
        end = (s.end[1], s.end[0]) if k < len(segs) - 1 else (segs[0].start[1], segs[0].start[0])
        if s.kind == "line":
            wp = wp.lineTo(*end)
        else:
            if s.mid is None:
                raise BuildError(f"Arc side {k + 1} has no mid point.")
            wp = wp.threePointArc((s.mid[1], s.mid[0]), end)
    wp = wp.close()
    solid = wp.revolve(360, (0, 0, 0), (0, 1, 0)).val()
    if not isinstance(solid, cq.Solid):
        solids = solid.Solids()
        if len(solids) != 1:
            raise BuildError(f"Revolve produced {len(solids)} bodies, expected 1.")
        solid = solids[0]
    if not solid.isValid():
        raise BuildError("The revolved solid failed the B-rep validity check.")
    log.info("Built revolved solid: volume %.3f mm³, %d faces", solid.Volume(), len(solid.Faces()))
    return solid
