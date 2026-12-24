"""The check of models built from their views: right ones pass, and ones that were made wrong on purpose do not."""

import copy
import math
from dataclasses import replace

import cadquery as cq
import pytest

import core.validate.plain_check as plain_check
from core.builders.layers import build_layers
from core.builders.revolved import build_revolved
from core.importers import load_drawing
from core.models.recipe import ProfileSegment, RevolvedPart
from core.pipeline import convert
from core.validate.drawing_check import reasons
from tests.integration.test_plates import Sheet, slotted_boss, stepped_disc


@pytest.fixture(scope="module", params=[(stepped_disc, 150), (stepped_disc, 300), (slotted_boss, 200)], ids=str)
def plate(request, tmp_path_factory):
    draw, dpi = request.param
    kept, real = [], plain_check.verify_plate
    with pytest.MonkeyPatch.context() as m:
        m.setattr(plain_check, "verify_plate", lambda p: kept.append(p) or real(p))
        res = convert(draw(tmp_path_factory.mktemp("v") / "part.png", dpi=dpi))
    return kept[0], res


def changed(p, how):
    q = copy.copy(p)
    q.layers, q.loops = copy.deepcopy(p.layers), copy.deepcopy(p.loops)
    how(q)
    q.body = build_layers(q)
    assert abs(q.body.Volume() - p.body.Volume()) > 1 or q.body.Center().sub(p.body.Center()).Length > 1e-4
    return plain_check.verify_plate(q)


def smallest(p):
    used = {i for y in p.layers for w in y.walls for i in (w.low, w.high) if p.loops[i].kind == "circle"}
    return min(used, key=lambda i: p.loops[i].radius)


def test_the_right_model_is_not_doubted(plate):
    v = plate[1].verification
    assert v["verdict"] in ("PASS", "PASS WITH CHECKS")
    assert v["dimension_summary"]["PASS"] >= 3 and not v["dimension_summary"]["FAIL"]
    assert min(q["edges_drawn"] for q in v["views"]) > 0.99
    assert max(q["largest_offset_mm"] for q in v["views"]) < 0.15
    assert any(r.startswith("Views:") for r in reasons(v))


def test_a_level_at_the_wrong_height_fails(plate):
    def higher(p):
        z = p.layers[-1].z0
        for y in p.layers:
            for o in (y, *y.walls):
                o.z0 += 0.4 * (abs(o.z0 - z) < 1e-9)
                o.z1 += 0.4 * (abs(o.z1 - z) < 1e-9)

    assert changed(plate[0], higher)["verdict"] == "FAIL"


def test_a_missing_hole_fails(plate):
    def without(p):
        i = smallest(p)
        for y in p.layers:
            y.walls = [w for w in y.walls if i not in (w.low, w.high)]

    assert changed(plate[0], without)["verdict"] == "FAIL"


def test_a_moved_hole_fails(plate):
    def moved(p):
        c = p.loops[smallest(p)]
        p.loops[smallest(p)] = replace(c, center=(c.center[0] + 0.4, c.center[1]))

    assert changed(plate[0], moved)["verdict"] == "FAIL"


def test_a_hole_a_little_too_large_never_passes(plate):
    def wider(p):
        p.loops[smallest(p)].radius += 0.2

    v = changed(plate[0], wider)
    assert v["verdict"] == "FAIL" or (v["verdict"] == "PASS WITH CHECKS" and v["view_notes"])


def ring(bore=20.0, long=24.0, step=48.0) -> RevolvedPart:
    a, b, r = bore / 2, 30.0, step / 2
    pts = [(0, a), (0, b), (10, b), (10, r), (long, r), (long, a)]
    kinds = ("plane", "outside", "plane", "outside", "plane", "bore")
    seg = [
        ProfileSegment(kind="line", start=p, end=q, face="plane" if k == "plane" else "cylinder", note="")
        for p, q, k in zip(pts, pts[1:] + pts[:1], kinds, strict=True)
    ]
    return RevolvedPart(segments=seg)


@pytest.fixture(scope="module")
def ring_page(tmp_path_factory):
    s = Sheet()
    x, y = 60, 90  # the section: its axis runs across the sheet
    s.line(x, y - 30, x + 10, y - 30)
    s.line(x, y + 30, x + 10, y + 30)
    for f in (-1, 1):
        s.line(x + 10, y + f * 30, x + 10, y + f * 24)
        s.line(x + 10, y + f * 24, x + 24, y + f * 24)
        s.line(x, y + f * 10, x + 24, y + f * 10)
        for i in range(5, 24, 5):
            s.line(x + i, y + f * 12, x + i - 4, y + f * 20, "thin")
    s.line(x, y - 30, x, y + 30)
    s.line(x + 24, y - 24, x + 24, y + 24)
    for d in (60, 48, 20):
        s.circle(190, y, d)
    for i, t in enumerate(("Ø60.0", "Ø48.0", "Ø20.0", "24.0", "10.0")):
        s.text(100, 40 + 8 * i, t)
    return load_drawing(s.save(tmp_path_factory.mktemp("r") / "ring.png", dpi=200)).pages[0]


@pytest.mark.parametrize(
    ("part", "good"),
    [(ring(), True), (ring(bore=20.8), False), (ring(long=24.8), False), (ring(step=47), False)],
    ids=["right", "bore", "length", "step"],
)
def test_a_turned_part_against_its_section(ring_page, part, good):
    solid = build_revolved(part)
    assert math.isfinite(solid.Volume())
    v = plain_check.verify_ring(solid, part.segments, ring_page)
    if good:
        assert v["verdict"] in ("PASS", "PASS WITH CHECKS") and {q["view"] for q in v["views"]} == {"section", "end view"}
    else:  # wrong, or not to be laid over the sheet at all
        assert v is None or v["verdict"] == "FAIL"


def test_holes_drawn_beside_the_axis_but_not_built_are_named(tmp_path):
    page = load_drawing(stepped_disc(tmp_path / "disc.png", dpi=300)).pages[0]
    disc = cq.Workplane("XY").circle(32).extrude(9).faces(">Z").workplane().circle(12).extrude(5)
    left = plain_check.holes_left(page, disc.val())
    assert len(left) == 2 and all("21 mm from the axis" in t for t in left)
    drilled = disc.faces("<Z").workplane().pushPoints([(-21, 0), (21, 0)]).hole(6)
    assert not plain_check.holes_left(page, drilled.val())
