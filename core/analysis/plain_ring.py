"""A plain ring on a worn scan: outside, bore and length are printed, and so are the lead of the bore and the edges.

Each half of the section loses other corners to its hatching.  Where the sheet says that both ends are alike ("2X"),
what one end lost is taken from the other, and lead and edges get their printed size."""

from __future__ import annotations

import logging

from shapely.affinity import scale as stretch
from shapely.geometry import box

from core.analysis.stated_ring import _details
from core.manual import InputError, PartInput, to_part
from core.models.drawing import Page

log = logging.getLogger(__name__)


def tidy_ring(sec, page: Page) -> bool:
    """Replaces the traced outline of ``sec`` by the ring the callouts describe, when that is what is drawn"""
    if not page.scanned or not sec.measured or sec.doubt or sec.part.cuts or sec.part.bore is not None:
        return False
    from core.importers.grey_look import words_of

    ring = [q for s in sec.part.segments for q in ((s.start, s.mid) if s.mid else (s.start,))]
    z0, z1 = min(q[0] for q in ring), max(q[0] for q in ring)
    inside, outside = min(q[1] for q in ring), max(q[1] for q in ring)
    if inside < 1 or outside - inside < 1:
        return False
    length, mid = z1 - z0, (z0 + z1) / 2
    drawn = sec.drawn_profile
    d0, d1 = drawn.bounds[0], drawn.bounds[2]
    other = stretch(drawn, -1, 1, origin=((d0 + d1) / 2, 0))
    middle = (inside + outside) / 2
    # material lost at one end is there at the other; a lead of the bore closed at one end is open at the other
    upper = drawn.union(other).intersection(box(d0 - 1, middle, d1 + 1, outside + 5))
    lower = drawn.intersection(other).intersection(box(d0 - 1, 0, d1 + 1, middle))
    both = upper.union(lower).buffer(0.01, join_style=2).buffer(-0.01, join_style=2)
    whole = box(d0, inside, d1, outside)
    if both.geom_type != "Polygon" or both.symmetric_difference(whole).area > 0.04 * whole.area:
        return False
    part = PartInput(outside=[(round(2 * outside, 6), round(length, 6))], inside=[(round(2 * inside, 6), round(length, 6))])
    _details(part, [t.text for t in page.texts] + words_of(page))
    if part.grooves or not part.lead or part.lead[0] > 0.3 * length:
        return False
    # the lead has to be drawn: a wedge missing at the bore, about as long as printed
    gap = whole.intersection(box(d0, inside, (d0 + d1) / 2, middle)).difference(both).buffer(-0.02).buffer(0.02)
    wedge = max(getattr(gap, "geoms", [gap]), key=lambda g: g.area)
    if wedge.is_empty or abs(wedge.bounds[2] - d0 - part.lead[0]) > 0.15 * part.lead[0] + 0.3:
        return False
    try:
        built = to_part(part)
    except InputError as exc:
        log.debug("No plain ring: %s", exc)
        return False
    segments = []
    for s in built.segments:
        move = lambda p: (p[0] - length / 2 + mid, p[1])  # noqa: E731
        segments.append(s.model_copy(update={"start": move(s.start), "end": move(s.end), "mid": move(s.mid) if s.mid else None}))
    n, angle = part.lead
    rise = max(s.start[1] for s in segments if s.start[1] < middle) - inside
    sec.part.segments = segments
    sec.drawn_profile = both
    sec.intended_shift = max(sec.intended_shift, 0.0) + abs(rise - (wedge.bounds[3] - inside)) + 0.05
    keep = ("callout", "slanted", "Could not estimate")
    sec.part.notes = [t for t in sec.part.notes if not any(k in t for k in keep)]
    edge = part.edges.get("left")
    said = f"Both ends are built alike, from their callouts: bore opened {n:g} mm long at {angle:g}°"
    sec.part.notes.append(said + (f", outer edges R{edge[1]:g}" if edge and edge[0] == "round" else "") + ". Please check.")
    return True
