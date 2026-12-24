"""Family B builder: a plate or block from its layers of outlines (see core.analysis.plate)."""

from __future__ import annotations

import logging
import math

import cadquery as cq

from core.analysis import layers as L
from core.builders.revolved import BuildError
from core.validate.remeasure import PLATE

log = logging.getLogger(__name__)
OVER = 1.0  # mm a cut runs on through an open side


def build_layers(p) -> cq.Shape:
    """One solid from a ``core.analysis.plate.Plate``"""
    done = None
    for n, y in enumerate(p.layers):
        body = _layer(p, n)
        if body is None:
            raise BuildError(f"No outline between {y.z0:g} and {y.z1:g} mm.")
        done = body if done is None else done.fuse(body)
    solids = done.clean().Solids()
    if len(solids) != 1 or not solids[0].isValid():
        raise BuildError(f"The outlines give {len(solids)} separate bodies." if len(solids) != 1 else "The solid is not valid.")
    solids[0].label = PLATE  # it stands on the plan view: its axis is z, whatever holes it has
    return solids[0]


def _layer(p, n: int) -> cq.Shape | None:
    y = p.layers[n]
    mid = (y.z0 + y.z1) / 2
    strips = [w for w in y.walls if p.loops[w.low].kind == "strip"]
    own = [w for w in y.walls if p.loops[w.low].kind != "strip"]
    area = {id(w): L.area_of(_outline(p, w, mid)) for w in own}
    own.sort(key=lambda w: -area[id(w)].area)
    plain = [w for w in own if w.low not in p.solid[n]]
    depth = {id(w): sum(1 for v in plain[:i] if L._inside(area[id(w)], area[id(v)])) for i, w in enumerate(plain)}
    body = None
    for level in range(max(depth.values(), default=-1) + 1):
        for w in (w for w in plain if depth[id(w)] == level):
            s = _wall(p, w, y.z0, y.z1)
            body = s if body is None else body.cut(s) if level % 2 else body.fuse(s)
    for w in (w for w in own if w.low in p.solid[n]):
        s = _wall(p, w, y.z0, y.z1)
        body = s if body is None else body.fuse(s)
    if body is None:
        return None
    for w in strips:
        body = body.cut(_wall(p, w, y.z0, y.z1))
    return body


def _outline(p, w, z: float):
    t = (z - w.z0) / (w.z1 - w.z0) if w.z1 > w.z0 else 0.0
    return L.between(p.loops[w.low], p.loops[w.high], w.share(t))


def _wall(p, w, z0: float, z1: float) -> cq.Shape:
    q = p.loops[w.low]
    if w.shape == "straight" or w.low == w.high:
        return _prism(q, z0, z1)
    if q.kind == "circle":
        return _turned(p, w, z0, z1)
    if w.shape == "line":
        a, b = _outline(p, w, z0), _outline(p, w, z1)
        return cq.Solid.makeLoft([_wire(a, z0), _wire(b, z1, a)], True)
    return _rounded(p, w, z0, z1)


def _wire(q, z: float, like=None) -> cq.Wire:
    if q.kind == "circle":
        return cq.Wire.makeCircle(q.radius, cq.Vector(*q.center, z), cq.Vector(0, 0, 1))
    if q.kind == "part":
        n, c = q.normal, q.center
        t = q.offset - (n[0] * c[0] + n[1] * c[1])
        half = math.sqrt(max(q.radius**2 - t * t, 0.0))
        m = (c[0] + n[0] * t, c[1] + n[1] * t)
        a, b = (cq.Vector(m[0] - s * n[1] * half, m[1] + s * n[0] * half, z) for s in (1, -1))
        far = cq.Vector(c[0] + n[0] * q.radius, c[1] + n[1] * q.radius, z)
        return cq.Wire.assembleEdges([cq.Edge.makeThreePointArc(a, far, b), cq.Edge.makeLine(b, a)])
    pts = L._matched(like, q) if like is not None else q.points
    return cq.Wire.makePolygon([cq.Vector(float(x), float(y), z) for x, y in pts], close=True)


def _prism(q, z0: float, z1: float) -> cq.Shape:
    return cq.Solid.extrudeLinear(_wire(q, z0), [], cq.Vector(0, 0, z1 - z0))


def _turned(p, w, z0: float, z1: float) -> cq.Shape:
    """A cone, or a round edge whose arc is a true arc"""
    a, b = _outline(p, w, z0), _outline(p, w, z1)
    at = lambda r, z: cq.Vector(r, 0, z)  # noqa: E731
    if w.shape == "line":
        side = cq.Edge.makeLine(at(a.radius, z0), at(b.radius, z1))
    else:
        mid = (z0 + z1) / 2
        side = cq.Edge.makeThreePointArc(at(a.radius, z0), at(_outline(p, w, mid).radius, mid), at(b.radius, z1))
    ring = cq.Wire.assembleEdges(
        [
            cq.Edge.makeLine(at(0, z0), at(a.radius, z0)),
            side,
            cq.Edge.makeLine(at(b.radius, z1), at(0, z1)),
            cq.Edge.makeLine(at(0, z1), at(0, z0)),
        ]
    )
    s = cq.Solid.revolve(cq.Face.makeFromWires(ring), 360, cq.Vector(0, 0, 0), cq.Vector(0, 0, 1))
    return s.translate(cq.Vector(*a.center, 0))


def _rounded(p, w, z0: float, z1: float) -> cq.Shape:
    """A straight-sided outline with a round edge: the space over (or under) each side, bounded by a cylinder, is cut off"""
    a, b = p.loops[w.low], p.loops[w.high]
    outer, inner = (a, b) if L.area_of(a).area > L.area_of(b).area else (b, a)
    d = abs(L.offset_of(a, b) or 0.0)
    if outer.kind != "polygon" or not d:
        raise BuildError("A round edge of this shape cannot be built.")
    body = _prism(outer, z0, z1)
    pts = outer.points
    flat, up = (z1, -1) if w.shape == "round_in" else (z0, 1)
    if (w.shape == "round_in") != (inner is b):
        raise BuildError("A hollow round edge of this shape cannot be built.")
    middle = L.area_of(outer).representative_point()
    r = w.size or d
    for i in range(len(pts)):
        m, e = pts[i], pts[(i + 1) % len(pts)] - pts[i]
        size = math.hypot(*e)
        e = e / size
        n = cq.Vector(e[1], -e[0], 0)
        if (middle.x - m[0]) * n.x + (middle.y - m[1]) * n.y > 0:
            n = n * -1
        o = cq.Vector(m[0] - e[0] * d, m[1] - e[1] * d, 0)
        at = lambda out, z, o=o, n=n: o + n * out + cq.Vector(0, 0, z)  # noqa: E731
        s = math.sqrt(0.5)
        wire = cq.Wire.assembleEdges(
            [
                cq.Edge.makeThreePointArc(at(0, flat + up * r), at(-r + r * s, flat + up * (r - r * s)), at(-r, flat)),
                cq.Edge.makeLine(at(-r, flat), at(-r, flat - up * OVER)),
                cq.Edge.makeLine(at(-r, flat - up * OVER), at(OVER, flat - up * OVER)),
                cq.Edge.makeLine(at(OVER, flat - up * OVER), at(OVER, flat + up * r)),
                cq.Edge.makeLine(at(OVER, flat + up * r), at(0, flat + up * r)),
            ]
        )
        body = body.cut(cq.Solid.extrudeLinear(wire, [], cq.Vector(e[0], e[1], 0) * (size + 2 * d)))
    return body


def volume_of(p) -> float:
    """Volume of the layers by their sections, to hold against the solid"""
    from core.analysis.plate import section_at

    total = 0.0
    for n, y in enumerate(p.layers):
        h = y.z1 - y.z0
        # Gauss points: exact for straight and cone-shaped walls
        for x, g in ((-math.sqrt(0.6), 5 / 18), (0.0, 8 / 18), (math.sqrt(0.6), 5 / 18)):
            total += g * h * section_at(p, n, y.z0 + h * (1 + x) / 2).area
    return total


__all__ = ["build_layers", "volume_of"]
