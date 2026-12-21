"""Coarse scans: circles in pieces, sizes that count only when the drawing agrees, grooves from their callouts."""

import math

import numpy as np
import pytest

from core.analysis import stated_ring
from core.analysis.circles import find_circles
from core.analysis.extra_holes import _without_grooves
from core.analysis.stepped_walls import read_steps
from core.builders.revolved import build_revolved
from core.importers.grey_look import sizes_in
from core.manual import Grooves, InputError, PartInput, check, steps_of, to_part
from core.models.drawing import Page, Segment, SegmentKind, TextSpan
from core.models.recipe import Cut, ProfileSegment, RevolvedPart


def line(*pts, w=0.4):
    return Segment(kind=SegmentKind.POLYLINE, points=list(pts), width=w)


def broken_circle(x, y, r, gap=6):
    """Arcs of 20 degrees with gaps between them, wobbling like a scan"""
    rng = np.random.default_rng(int(r * 10))
    out = []
    for a in range(0, 360, 20):
        t = np.radians(np.linspace(a, a + 20 - gap, 6))
        q = r + rng.uniform(-0.04, 0.04, 6)
        out.append(line(*zip(x + q * np.cos(t), y + q * np.sin(t), strict=True)))
    return out


def text(s, x=10, y=10):
    return TextSpan(text=s, bbox=(x, y, x + 10, y + 3), origin=(x, y + 3))


def ring_page(outer, bore, length, k, texts, shift=0.0):
    x, y = 60.0, 80.0
    segs = broken_circle(x, y, outer * k / 2) + broken_circle(x, y, bore * k / 2)
    x0, x1, y = 130.0, 130.0 + length * k, y + shift
    for r in (outer * k / 2, bore * k / 2):
        segs += [line((x0, y + s * r), (x1, y + s * r)) for s in (-1, 1)]
    segs += [line((q, y - outer * k / 2), (q, y + outer * k / 2)) for q in (x0, x1)]
    page = Page(index=0, width_mm=297, height_mm=210, segments=segs, texts=[text(t) for t in texts], scanned=True)
    page._extra = []
    return page


def test_circles_in_pieces_are_found():
    page = Page(
        index=0, width_mm=200, height_mm=150, scanned=True, segments=broken_circle(80, 70, 30) + broken_circle(80, 64, 11)
    )
    got = sorted((round(x), round(y), round(r[0], 1)) for x, y, r in find_circles(page))
    assert got == [(80, 64, 11.0), (80, 70, 30.0)]


@pytest.mark.parametrize("k, shift", [(1.0, 0.0), (0.5, 3.0), (0.707, -2.0)])
def test_a_ring_is_read_at_any_print_size_and_beside_the_axis(k, shift):
    got = stated_ring.read_ring(ring_page(83.6, 61.3, 28.4, k, ["Ø83.60", "Ø61.3", "28.40", "83 HRS"], shift))
    assert got.part.outside == [(83.6, 28.4)] and got.part.inside == [(61.3, 28.4)]


def test_sizes_that_do_not_fit_the_drawing_are_not_used():
    assert stated_ring.read_ring(ring_page(83.6, 61.3, 28.4, 0.5, ["Ø90.10", "Ø50.2", "28.40"])) is None


def test_the_gauge_ball_touches_the_flanks_of_the_grooves():
    g = Grooves(count=5, pitch=3.56, ball=2.5, over=64.2, angle=40, radius=0.5)
    part = to_part(
        PartInput(outside=[(62.6, 22.0)], inside=[(41.0, 22.0)], edges={"left": ("round", 0.5)}, grooves=g, lead=(2.0, 15.0))
    )
    solid = build_revolved(part)
    box = solid.BoundingBox()
    assert solid.isValid() and box.zlen == pytest.approx(22) and box.xlen == pytest.approx(62.6, abs=0.01)
    import cadquery as cq

    ball = cq.Workplane("XY", origin=(g.over / 2 - g.ball / 2, 0, 11)).sphere(g.ball / 2).val()
    assert ball.distance(solid) < 1e-3 and ball.intersect(solid).Volume() < 1e-3
    assert "5 grooves" in g.text()


def test_grooves_that_do_not_fit_are_refused():
    g = Grooves(count=9, pitch=3.56, ball=2.5, over=64.2, angle=40, radius=0.5)
    with pytest.raises(InputError):
        to_part(PartInput(outside=[(62.6, 22.0)], grooves=g))
    with pytest.raises(InputError):
        check(PartInput(outside=[(62.6, 10.0), (50, 12)], grooves=g))


def test_flange_body_and_bore_with_three_axes():
    x, y = 70.0, 90.0
    big, small, bore = 24.0, 13.0, 4.7
    segs = broken_circle(x, y, big) + broken_circle(x, y - 7.2, small) + broken_circle(x, y - 13.0, bore)
    page = Page(
        index=0,
        width_mm=297,
        height_mm=210,
        segments=segs,
        texts=[text(t) for t in ("26.0", "38.3", "45.6", "7.2")],
        scanned=True,
    )
    page._extra = []
    x0, xf, x1 = 140.0, 140.0 + 38.3, 140.0 + 45.6
    a, b, c, d = y - 7.2 - small, y - 13 - bore, y - 13 + bore, y - 7.2 + small
    from shapely.geometry import Polygon

    from core.analysis import section_profile as sp

    walls = [
        Polygon([(x0, a), (xf, a), (xf, y - big), (x1, y - big), (x1, b), (x0, b)]),
        Polygon([(x0, c), (x1, c), (x1, y + big), (xf, y + big), (xf, d), (x0, d)]),
    ]
    old, sp._MATERIALS = sp._MATERIALS, (page.segments, walls)
    try:
        got = read_steps(page).part
    finally:
        sp._MATERIALS = old
    assert got.outside == [(48.0, 7.3)]
    boss, hole = got.cuts
    assert (boss.shape, boss.size, boss.x, boss.depth, boss.end) == ("boss", 26.0, 7.2, 38.3, "left")
    assert hole.size == 9.4 and hole.x == pytest.approx(13.0, abs=0.05)
    solid = build_revolved(to_part(got))
    want = math.pi * (24**2 * 7.3 + 13**2 * 38.3 - 4.7**2 * 45.6)
    assert solid.Volume() == pytest.approx(want, rel=2e-3) and solid.BoundingBox().zlen == pytest.approx(45.6)


def test_a_drilled_hole_does_not_become_a_ring_groove():
    pts = [(0, 10), (0, 18.5), (0, 18.6), (9, 18.6), (10, 20), (9, 21.4), (0, 21.4), (0, 21.5), (0, 30), (25, 30), (25, 10)]
    segs = [ProfileSegment(kind="line", start=p, end=q) for p, q in zip(pts, pts[1:] + pts[:1], strict=True)]
    part = RevolvedPart(segments=segs)
    whole = _without_grooves(part, [Cut(size=2.8, x=20, start=0, depth=9)], 0.0)
    assert build_revolved(whole).Volume() == pytest.approx(math.pi * (30**2 - 10**2) * 25, rel=1e-6)
    assert steps_of(whole).outside == [(60.0, 25.0)]


def test_a_number_without_its_point_is_still_a_candidate():
    assert {61.45} <= sizes_in(["61 45±0.03"]) and 38.2 in sizes_in(["38 2±0.05"])


def test_a_thread_line_does_not_cut_the_stud_off_its_shaft():
    from shapely.geometry import Polygon, box

    from core.analysis.section_profile import _join_hatched

    shaft, stud, other = box(0, 0, 30, 12), box(30, 0, 42, 7), box(60, 0, 70, 5)
    hatched = [Polygon([(0, 0), (42, 0), (42, 7), (30, 7), (30, 12), (0, 12)])]
    got = _join_hatched(shaft, [shaft, stud, other], hatched, lambda x, y: (x, y))
    assert got.area == pytest.approx(shaft.area + stud.area)
    assert _join_hatched(shaft, [shaft, stud], [shaft], lambda x, y: (x, y)).area == pytest.approx(shaft.area)
