"""Sheets that are hard to read: outlines with odd corners, numbers read in part, weights in a cell, measured parts."""

import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from core.analysis import measured as ms
from core.analysis.as_drawn import Stretch, misses, outline_of
from core.analysis.dim_parse import DimKind, parse_dim_text
from core.analysis.end_views import Ring, _within_hatching, _without_rims
from core.analysis.titleblock import mass_cell_kg, parse_mass_kg
from core.importers.second_look import SIZE, agrees, clean
from core.models.drawing import Page, Segment, TextSpan
from core.models.recipe import Cut


def _text(text, x, y, w=10.0, h=3.0):
    return TextSpan(text=text, bbox=(x, y, x + w, y + h), origin=(x, y + h))


# ---- outlines kept as drawn
def test_a_relief_groove_keeps_its_drawn_shape_at_the_solved_sizes():
    # a stepped sleeve with an undercut that is neither a fillet nor a chamfer; drawn 1 % too large
    ring = [(0, 5), (30, 5), (30, 13), (26, 13), (26, 9.8), (24.5, 9.8), (23.7, 10), (0, 10)]
    drawn = [(1.01 * z, 1.01 * r) for z, r in ring]
    prims = [("line", a, b) for a, b in zip(drawn, drawn[1:] + drawn[:1], strict=True)]
    fz = Stretch([1.01 * z for z in (0, 26, 30)], [0, 26, 30])
    fr = Stretch([1.01 * r for r in (5, 10, 13)], [5, 10, 13], fixed=0.0)
    out = outline_of(prims, fz, fr, {})
    got = [s.start for s in out]
    assert len(got) == len(ring)
    for want in ((0, 5), (30, 13), (26, 13), (0, 10)):
        assert min(math.dist(want, q) for q in got) < 1e-6
    assert min(math.dist((24.5, 9.8), q) for q in got) < 0.02
    assert misses(out, Polygon(drawn), fz, fr) < 1e-6


def test_an_outline_that_crosses_itself_is_never_taken():
    fz = Stretch([0, 10], [0, 10])
    bow = [((0, 1), (10, 5)), ((10, 5), (10, 1)), ((10, 1), (0, 5)), ((0, 5), (0, 1))]
    out = outline_of([("line", a, b) for a, b in bow], fz, Stretch([1, 5], [1, 5]), {})
    assert misses(out, Polygon([(0, 1), (10, 1), (10, 5), (0, 5)]), fz, fz) == math.inf


# ---- the second look at a scan
@pytest.mark.parametrize(
    "first, second, same",
    [
        ("3?.?0", "38.40", True),
        ("Ø?4.??", "Ø64.91", True),
        ("#4.91", "Ø64.91", True),
        ("3?.?0", "48.40", False),
        ("??", "12", False),
    ],
)
def test_a_second_reading_must_agree_with_the_first(first, second, same):
    assert agrees(first, clean(second)) is same


def test_usual_slips_of_the_reader_are_put_right():
    assert clean("$68.O :") == "Ø68.0"
    assert clean("2x2.9") == "2X2.9"
    assert SIZE.fullmatch(clean("38.40-")) and not SIZE.fullmatch(clean("PLACE"))


# ---- weight
def test_weight_in_a_cell_of_the_title_block():
    page = Page(
        index=0,
        width_mm=420,
        height_mm=297,
        texts=[_text("WEIGHT (GR)", 300, 200), _text("91,5", 320, 200), _text("7", 320, 230)],
    )
    assert mass_cell_kg(page) == pytest.approx(0.0915)
    page.texts[0] = _text("GEWICHT/WEIGHT", 300, 200)
    assert mass_cell_kg(page) == pytest.approx(0.0915)
    assert mass_cell_kg(
        Page(index=0, width_mm=420, height_mm=297, texts=[_text("GEWICHT/WEIGHT (GR): 47", 300, 200)])
    ) == pytest.approx(0.047)


def test_an_old_weight_in_a_revision_note_is_not_the_weight():
    assert parse_mass_kg(["WEIGHT WAS 52.6 gms", "WEIGHT: 41 gms"]) == pytest.approx(0.041)


# ---- measured sizes
def test_a_plus_minus_that_is_drawn_is_understood():
    d = parse_dim_text("17,35 0,04")
    assert (d.value, d.lower, d.upper) == pytest.approx((17.35, 17.31, 17.39))


def test_a_size_found_twice_needs_decimals_on_the_sheet():
    numbers = [ms.Number(62.4, None, 1.0), ms.Number(30.0, None, 0.25)]
    d = ms.measured_dimension(DimKind.DIAMETER, 62.41, numbers, False)
    assert ms.found_twice(d, numbers, False)
    d = ms.measured_dimension(DimKind.LINEAR, 30.0, numbers, False)
    assert d.parsed.value == 30 and not ms.found_twice(d, numbers, False)


def test_a_front_view_is_not_taken_for_a_section():
    t = np.linspace(0, 2 * math.pi, 73)
    circle = [Segment(kind="polyline", points=[(50 + 20 * math.cos(a), 50 + 20 * math.sin(a)) for a in t])]
    assert ms.is_round_view(circle, (30, 30, 70, 70))
    box = [Segment(kind="polyline", points=[(30, 30), (70, 30), (70, 70), (30, 70), (30, 30)])]
    assert not ms.is_round_view(box, (30, 30, 70, 70))


# ---- suggestions
def test_the_chamfer_circle_of_a_hole_is_not_a_second_hole():
    unseen = "its depth is not shown in the section, through is assumed"
    cuts = [(Cut(size=8.4, x=3), unseen), (Cut(size=7.4, x=3), "through"), (Cut(size=7.4, x=-6), "through")]
    assert [c.size for c, _ in _without_rims(cuts)] == [7.4, 7.4]


def test_extension_lines_beyond_the_hatched_walls_are_no_faces():
    faces = [(x, np.array([[0.0, 5.0]])) for x in (10.0, 40.0, 46.0, 58.0)]
    walls = [(10.0, 10.0, 41.0, 14.0), (10.0, 25.0, 41.0, 30.0)]
    (x0, x1, _), hatched = _within_hatching((10.0, 58.0, faces), Ring(0, 20, 10), walls, False)
    assert hatched and (x0, x1) == (10.0, 41.0)
