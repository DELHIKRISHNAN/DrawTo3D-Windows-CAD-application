import pytest

from core.analysis.titleblock import (
    parse_general_tolerances,
    parse_mass_kg,
    parse_projection,
    parse_scale,
    parse_title_block,
    parse_units,
)
from core.models.drawing import Page, Projection, TextSpan, Units


@pytest.mark.parametrize(
    "text,expected",
    [("1:1", (1, 1)), ("2 : 1", (2, 1)), ("SCALE 1:2", (1, 2)), ("1:2.5", (1, 2.5)), ("NTS", None), (None, None), ("0:1", None)],
)
def test_parse_scale(text, expected):
    assert parse_scale(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ALL DIMENSIONS ARE IN MILLIMETERS", Units.MM),
        ("DIMENSIONS IN MM", Units.MM),
        ("DIMENSIONS ARE IN INCHES", Units.INCH),
        ("UNITS: IN", Units.INCH),
        ("DIMENSIONS IN MM [INCHES]", Units.MM),
        ("NO UNITS HERE", None),
    ],
)
def test_parse_units(text, expected):
    assert parse_units(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("THIRD ANGLE PROJECTION", Projection.THIRD_ANGLE),
        ("3RD ANGLE", Projection.THIRD_ANGLE),
        ("First-angle projection", Projection.FIRST_ANGLE),
        ("1ST ANGLE", Projection.FIRST_ANGLE),
        ("nothing", Projection.UNKNOWN),
        ("FIRST ANGLE / THIRD ANGLE", Projection.UNKNOWN),
    ],
)
def test_parse_projection(text, expected):
    assert parse_projection(text) == expected


def test_general_tolerances_formats():
    gt = parse_general_tolerances(["TOLERANCES: X.X ±0.1   X.XX ±0.05", "X ±0.5", "ANGULAR ±0.5°", ".XXX +/- 0.005"])
    assert gt.linear == {1: 0.1, 2: 0.05, 0: 0.5, 3: 0.005}
    assert gt.angular_deg == 0.5


def test_general_tolerances_words_and_minutes():
    gt = parse_general_tolerances(["ONE PLACE DECIMAL ±0.2", "TWO PLACE DECIMAL ±0.02", "ANGLES ±30'"])
    assert gt.linear == {1: 0.2, 2: 0.02}
    assert gt.angular_deg == pytest.approx(0.5)


@pytest.mark.parametrize(
    "rows,expected",
    [(["MASS: 0.190 kg"], 0.19), (["WEIGHT 190 g"], 0.19), (["MASS 1 LB"], 0.45359237), (["nothing"], None)],
)
def test_mass(rows, expected):
    assert parse_mass_kg(rows) == (pytest.approx(expected) if expected else None)


def _span(text, x, y, size=3.0):
    return TextSpan(text=text, bbox=(x, y - size, x + 0.6 * size * len(text), y), origin=(x, y), size=size)


def test_missing_fields_are_flagged_not_guessed():
    page = Page(index=0, width_mm=420, height_mm=297, texts=[_span("HELLO", 10, 10)])
    tb = parse_title_block(page)
    assert tb.units == Units.MM  # spec default ...
    fields = {f.field: f.level for f in tb.flags}
    assert fields["units"] == "question"  # ... but the user is asked to confirm
    assert fields["projection"] == "question"
    assert fields["scale"] == "warning"
    assert tb.projection == Projection.UNKNOWN


def test_detail_view_scale_is_not_sheet_scale():
    page = Page(
        index=0,
        width_mm=420,
        height_mm=297,
        texts=[_span("DETAIL B SCALE 2:1", 300, 270), _span("SCALE", 20, 100), _span("1:1", 40, 100)],
    )
    assert parse_title_block(page).sheet_scale == (1, 1)
