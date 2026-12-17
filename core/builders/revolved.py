"""Family A builder: revolve the recipe's closed half-profile 360° about Z.

Deterministic: the same recipe always gives the same solid.
"""

from __future__ import annotations

import logging

import cadquery as cq

from core.models.recipe import RevolvedPart

log = logging.getLogger(__name__)


class BuildError(RuntimeError):
    pass


def build_revolved(part: RevolvedPart) -> cq.Solid:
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
