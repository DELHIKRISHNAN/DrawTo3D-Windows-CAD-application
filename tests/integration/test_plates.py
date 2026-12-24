"""Plates and blocks drawn as a plan with a front and a side view, and flats milled on turned parts."""

import math

import numpy as np
import pymupdf
import pytest
from PIL import Image

from core.analysis.dim_parse import parse_dim_text
from core.analysis.flats import measure_flats
from core.builders.revolved import build_revolved
from core.models.recipe import Cut, PartFamily, ProfileSegment, RevolvedPart
from core.pipeline import convert

MM = 72 / 25.4


class Sheet:
    def __init__(self):
        self.doc = pymupdf.open()
        self.page = self.doc.new_page(width=297 * MM, height=210 * MM)
        self.bold, self.thin, self.dash = (self.page.new_shape() for _ in range(3))
        self.thin.draw_rect(pymupdf.Rect(8 * MM, 8 * MM, 289 * MM, 202 * MM))

    def p(self, x, y):
        return pymupdf.Point(x * MM, y * MM)

    def line(self, x0, y0, x1, y1, on="bold"):
        getattr(self, on).draw_line(self.p(x0, y0), self.p(x1, y1))
        if on == "dash":  # every hidden line starts with a whole dash
            self.dash.finish(width=0.13 * MM, dashes="[4 2] 0", color=(0.4,) * 3, closePath=False)

    def rect(self, x, y, w, h):
        for q in ((x, y, x + w, y), (x + w, y, x + w, y + h), (x + w, y + h, x, y + h), (x, y + h, x, y)):
            self.line(*q)

    def circle(self, x, y, d, on="bold"):
        getattr(self, on).draw_circle(self.p(x, y), d / 2 * MM)

    def text(self, x, y, s, turn=0):
        self.page.insert_text(self.p(x, y), s, fontsize=3.5 * MM, fontname="helv", rotate=turn)

    def save(self, path, dpi=0):
        self.bold.finish(width=0.35 * MM, closePath=False)
        self.thin.finish(width=0.1 * MM, closePath=False)
        for s in (self.bold, self.thin, self.dash):
            s.commit()
        if dpi:
            pix = self.page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            Image.frombytes("L", (pix.width, pix.height), pix.samples).save(path, dpi=(dpi, dpi))
        else:
            self.doc.save(str(path))
        return path


def stepped_disc(path, front_high=9.0, **kw):
    """Ø64 x 9 with a round step Ø24 x 5 on top, a hole Ø10 through both and two holes Ø6 beside it"""
    s = Sheet()
    for d in (64, 24, 10):
        s.circle(80, 60, d)
    for x in (59, 101):
        s.circle(x, 60, 6)
    for cx in (80, 190):  # front view below the plan, side view beside it
        base = 150
        s.rect(cx - 32, base - front_high, 64, front_high)
        s.rect(cx - 12, base - 14, 24, 5)
        for x in (cx - 5, cx + 5):
            s.line(x, base, x, base - 14, "dash")
        for x in (56, 62, 98, 104) if cx == 80 else (cx - 3, cx + 3):
            s.line(x, base, x, base - 9, "dash")
    s.text(100, 22, "Ø64")
    s.text(118, 30, "Ø24")
    s.text(122, 40, "Ø10")
    s.text(30, 40, "2X Ø6")
    s.text(76, 98, "42")
    s.text(120, 146, "9")
    s.text(120, 138, "14")
    return s.save(path, **kw)


def slotted_boss(path, **kw):
    """Ø70 x 9 with a boss Ø26 x 2.5 on it, a hole Ø15 to 1.5 under the disc's top, and a slot 10 wide down to z=3;
    every upper edge of the boss has a bevel of 1 mm"""
    s = Sheet()
    cx, cy, base = 80, 60, 150
    s.circle(cx, cy, 70)
    chord = lambda r, h: math.sqrt(r * r - h * h)  # noqa: E731
    for r, h in ((13, 5), (12, 6), (8.5, 6), (7.5, 5)):  # rounds end where the bevelled slot cuts them
        a = math.degrees(math.asin(h / r))
        for a0, a1 in ((a, 180 - a), (180 + a, 360 - a)):
            q = [(cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t))) for t in np.linspace(a0, a1, 60)]
            for (x0, y0), (x1, y1) in zip(q, q[1:], strict=False):
                s.line(x0, y0, x1, y1)
    for f in (-1, 1):
        s.line(cx - chord(35, 5), cy + f * 5, cx + chord(35, 5), cy + f * 5)
        for g in (-1, 1):
            s.line(cx + g * chord(8.5, 6), cy + f * 6, cx + g * chord(12, 6), cy + f * 6)
            s.line(cx + g * chord(13, 5), cy + f * 5, cx + g * chord(12, 6), cy + f * 6)
            s.line(cx + g * chord(7.5, 5), cy + f * 5, cx + g * chord(8.5, 6), cy + f * 6)
    # front view, along the slot's side
    rim = chord(35, 5)  # the slot takes the widest part of the disc away
    s.line(cx - 35, base, cx + 35, base)
    s.line(cx - rim, base - 9, cx + rim, base - 9)
    for g in (-1, 1):
        s.line(cx + g * 35, base, cx + g * 35, base - 3)
        s.line(cx + g * 35, base - 3, cx + g * rim, base - 3)
        s.line(cx + g * rim, base - 3, cx + g * rim, base - 9)
    s.line(cx - rim, base - 3, cx + rim, base - 3, "dash")
    lo, hi = chord(13, 5), chord(12, 6)
    at = [(-lo, 9), (-lo, 10.5), (-hi, 11.5), (hi, 11.5), (lo, 10.5), (lo, 9)]
    for (x0, z0), (x1, z1) in zip(at, at[1:], strict=False):
        s.line(cx + x0, base - z0, cx + x1, base - z1)
    s.line(cx - lo, base - 10.5, cx + lo, base - 10.5)
    b0, b1 = chord(7.5, 5), chord(8.5, 6)
    for g in (-1, 1):
        s.line(cx + g * b0, base - 7.5, cx + g * b0, base - 10.5, "dash")
        s.line(cx + g * b0, base - 10.5, cx + g * b1, base - 11.5, "dash")
    s.line(cx - b0, base - 7.5, cx + b0, base - 7.5, "dash")
    # side view, into the slot
    sx = 190
    for g in (-1, 1):
        at = [(5, 3), (5, 10.5), (6, 11.5), (12, 11.5), (13, 10.5), (13, 9)]
        at2 = [(5, 9), (35, 9), (35, 0), (0, 0)]
        for q in (at, at2, [(0, 3), (5, 3)], [(5, 10.5), (13, 10.5)]):
            for (x0, z0), (x1, z1) in zip(q, q[1:], strict=False):
                s.line(sx + g * x0, base - z0, sx + g * x1, base - z1)
        for q in ([(5, 7.5), (7.5, 7.5), (7.5, 10.5), (8.5, 11.5)],):
            for (x0, z0), (x1, z1) in zip(q, q[1:], strict=False):
                s.line(sx + g * x0, base - z0, sx + g * x1, base - z1, "dash")
    for x, y, t in ((104, 20, "Ø70"), (118, 30, "Ø26"), (122, 40, "Ø15"), (120, 146, "9"), (120, 136, "11.5"), (230, 146, "3")):
        s.text(x, y, t)
    s.text(186, 160, "10")
    return s.save(path, **kw)


@pytest.mark.parametrize("dpi", [150, 200, 300, 400])
def test_small_bevels_are_neither_rounds_nor_left_out(tmp_path, dpi):
    res = convert(slotted_boss(tmp_path / "boss.png", dpi=dpi))
    kinds = [f.geomType() for f in res.solid.Faces()]
    assert "TORUS" not in kinds and kinds.count("CONE") == 4
    top = max(res.solid.Faces(), key=lambda f: f.Center().z).BoundingBox()
    assert top.xmax == pytest.approx(math.sqrt(12**2 - 6**2), abs=0.02)
    assert min(abs(top.ymin), abs(top.ymax)) == pytest.approx(6, abs=0.01)
    import cadquery as cq

    want = cq.Workplane().circle(35).extrude(9).faces(">Z").workplane().circle(13).extrude(2.5).faces(">Z").chamfer(1)
    bore = cq.Workplane(origin=(0, 0, 7.5)).circle(7.5).extrude(9)
    mouth = cq.Workplane(origin=(0, 0, 10.5)).circle(7.5).workplane(offset=1).circle(8.5).loft()
    slot = cq.Workplane("YZ").polyline([(-5, 3), (5, 3), (5, 10.5), (6, 11.5), (-6, 11.5), (-5, 10.5)]).close()
    want = want.cut(bore).cut(mouth).cut(slot.extrude(50, both=True))
    assert res.solid.Volume() == pytest.approx(want.val().Volume(), rel=2e-4)


def drilled_block(path):
    """70 x 46 x 12, two holes Ø8 through at 20 mm either side of the middle"""
    s = Sheet()
    s.rect(45, 37, 70, 46)
    for x in (60, 100):
        s.circle(x, 60, 8)
    s.rect(45, 138, 70, 12)
    for x in (56, 64, 96, 104):
        s.line(x, 138, x, 150, "dash")
    s.rect(167, 138, 46, 12)
    for x in (186, 194):
        s.line(x, 138, x, 150, "dash")
    for x, y, t in ((76, 30, "70"), (30, 60, "46"), (120, 145, "12"), (110, 50, "2X Ø8"), (76, 92, "40")):
        s.text(x, y, t)
    return s.save(path)


@pytest.mark.parametrize("name", ["sheet.pdf", "sheet.png"])
def test_a_stepped_disc_is_built_from_its_three_views(tmp_path, name):
    path = stepped_disc(tmp_path / name, dpi=200 if name.endswith("png") else 0)
    res = convert(path, tmp_path / "out.step")
    assert res.recipe.family == PartFamily.PRISMATIC
    want = math.pi / 4 * (64**2 * 9 + 24**2 * 5 - 10**2 * 14 - 2 * 6**2 * 9)
    assert res.solid.isValid() and len(res.solid.Solids()) == 1
    assert res.solid.Volume() == pytest.approx(want, rel=0.002)
    assert (tmp_path / "out.step").stat().st_size > 1000
    assert res.verification["verdict"] in ("PASS", "PASS WITH CHECKS")  # laid over its views


def test_a_block_with_two_holes(tmp_path):
    res = convert(drilled_block(tmp_path / "block.pdf"))
    box = res.solid.BoundingBox()
    assert sorted((round(box.xlen, 3), round(box.ylen, 3), round(box.zlen, 3))) == [12, 46, 70]
    assert res.solid.Volume() == pytest.approx(70 * 46 * 12 - 2 * math.pi * 16 * 12, rel=0.002)


def test_views_that_disagree_give_no_plate(tmp_path):
    from core.flat import plate_of
    from core.importers import load_drawing

    s = Sheet()  # the front view belongs to another part: its steps are nowhere in the plan
    s.circle(80, 60, 64)
    s.rect(48, 141, 64, 9)
    s.rect(60, 125, 10, 16)
    s.rect(158, 141, 64, 9)
    s.text(100, 22, "Ø64")
    assert plate_of(load_drawing(s.save(tmp_path / "odd.pdf"))) is None


def test_views_whose_frames_lie_a_pixel_apart_share_one_bottom():
    from core.analysis.layers import _on_one_base

    side = [(0.0, 500.0), (47.0, 480.0), (59.0, 90.0)]
    front = [(1.0, 500.0), (42.4, 60.0), (48.0, 500.0), (60.0, 90.0)]
    assert _on_one_base([front, side])[0] == [(z - 1, n) for z, n in front]
    marked = [(1.0, 500.0), (42.4, 60.0), (59.0, 90.0)]  # only the bottom line is off: a mark sits on it
    assert _on_one_base([marked, side])[0] == marked


# ----------------------------------------------------------------------------- flats
def sleeve_with_flats(path, deep=4.0):
    """Ø22 x 40 with a flange Ø30 x 6, bore Ø9 lying 4 mm beside the axis; two flats 15 mm apart on the plain end.
    All views at 2:1"""
    from shapely.geometry import LineString, Polygon

    k = 2.0
    s = Sheet()
    cx, top = 60.0, 30.0
    for side in (-1, 1):
        inner = 4 + side * 4.5
        wall = [(inner, 0), (side * 11, 0), (side * 11, 34), (side * 15, 34), (side * 15, 40), (inner, 40)]
        at = [(cx + x * k, top + z * k) for x, z in wall]
        for a, b in zip(at, at[1:] + at[:1], strict=True):
            s.line(*a, *b)
        area = Polygon(at).buffer(-1e-6)
        for c in np.arange(-200, 300, 3.2):
            hit = area.intersection(LineString([(0, c), (200, c + 200)]))
            for g in getattr(hit, "geoms", [hit]):
                if g.length > 0.2:
                    s.line(*g.coords[0], *g.coords[-1], "thin")
    for z in (0, 40):
        s.line(cx - 0.5 * k, top + z * k, cx + 8.5 * k, top + z * k)
    # end view: the flats are chords of the Ø22
    ex, ey = 60.0, 160.0
    for d in (22, 30):
        s.circle(ex, ey, d * k)
    s.circle(ex + 4 * k, ey, 9 * k)
    half = math.sqrt(11**2 - 7.5**2) * k
    for y in (-7.5, 7.5):
        s.line(ex - half, ey + y * k, ex + half, ey + y * k)
    # side view, turned by 90°
    sx = 150.0
    line = [(7.5, 0), (7.5, deep), (11, deep), (11, 34), (15, 34), (15, 40)]
    for side in (-1, 1):
        at = [(sx + side * x * k, top + z * k) for x, z in line]
        for a, b in zip(at, at[1:], strict=False):
            s.line(*a, *b)
    s.line(sx - 15, top, sx + 15, top)
    for z in (34, 40):
        s.line(sx - 15 * k, top + z * k, sx + 15 * k, top + z * k)
    for x, y, t in (
        (cx - 8, top - 8, "Ø22±0.1"),
        (cx - 8, top + 90, "Ø9±0.1"),
        (cx - 8, top + 97, "Ø30±0.2"),
        (cx - 34, top - 4, "4±0.1"),
        (sx + 40, top + 40, "40±0.2"),
        (sx + 40, top + 70, "6±0.1"),
        (sx + 25, top + 6, f"{deep:g}±0.1"),
        (100, 160, "15±0.1"),
        (cx - 12, top + 105, "SECTION A-A"),
        (230, 190, "SCALE  2:1"),
    ):
        s.text(x, y, t)
    return s.save(path)


def test_flats_on_the_end_of_a_sleeve(tmp_path):
    res = convert(sleeve_with_flats(tmp_path / "sleeve.pdf"), tmp_path / "out.step")
    flats = [c for c in res.recipe.revolved.cuts if c.shape == "flat"]
    assert [(c.size, c.depth, c.x, abs(c.y)) for c in flats] == [(7.5, 4.0, 0.0, 1.0)] * 2
    segment = 11**2 * math.acos(7.5 / 11) - 7.5 * math.sqrt(11**2 - 7.5**2)
    want = math.pi * (11**2 * 34 + 15**2 * 6 - 4.5**2 * 40) - 2 * segment * 4
    assert res.solid.isValid() and res.solid.Volume() == pytest.approx(want, rel=1e-4)
    rows = {r["text"]: r for r in res.verification["dimensions"]}
    assert rows["15±0.1"]["status"] == rows["4±0.1"]["status"] == "PASS"
    assert rows["15±0.1"]["measured"] == pytest.approx(15, abs=1e-6)


def bar(r=10.0, n=30.0):
    ring = [(0.0, 0.0), (0.0, r), (n, r), (n, 0.0)]
    pairs = zip(ring, ring[1:] + ring[:1], strict=True)
    return [ProfileSegment(kind="line", start=a, end=b) for a, b in pairs]


@pytest.mark.parametrize("end", ["left", "right"])
def test_flat_with_a_groove_at_its_foot(end):
    c = Cut(shape="flat", size=6.0, x=0.6, y=0.8, end=end, depth=5.0, bevel=0.4, relief=0.7, relief_depth=5.5)
    part = RevolvedPart(segments=bar(), cuts=[c])
    solid = build_revolved(part)
    got = measure_flats(solid, part)[0]
    assert got["depth"] == pytest.approx(5) and got["relief"] == pytest.approx(0.7) and got["bevel"] == pytest.approx(0.4)
    assert got["relief depth"] == pytest.approx(5.5) and got["from the far side"] == pytest.approx(16)
    at = solid.BoundingBox()
    near = 1.0 if end == "left" else at.zmax - 1
    assert not solid.isInside((8 * 0.6, 8 * 0.8, near)) and solid.isInside((-8 * 0.6, -8 * 0.8, near))
    assert solid.isInside((8 * 0.6, 8 * 0.8, at.zmax - near))


@pytest.mark.parametrize(("text", "count", "value"), [("2X47.30", 2, 47.3), ("3X2.34±0.05", 3, 2.34), ("2X4.2", 2, 4.2)])
def test_a_count_without_its_space(text, count, value):
    d = parse_dim_text(text)
    assert (d.multiplier, d.value) == (count, value)


def test_a_model_shorter_than_the_printed_lengths_fails(tmp_path):
    from core.validate.drawing_check import reasons, verify
    from tests.integration.test_drawing_styles import make_sleeve

    res = convert(make_sleeve(tmp_path / "s.pdf", offset=0.0))
    sec = res.section
    assert verify(res)["verdict"] != "FAIL"
    # the same reading, but of a detail: the printed lengths fit nowhere in it
    lengths = [k for k, d in enumerate(sec.dims) if d.parsed.kind.value == "linear" and d.parsed.upper is not None]
    assert len(lengths) >= 2
    for k in lengths:
        sec.dims[k].parsed.value *= 5
        sec.used.pop(k, None)
    sec.annotations = [a for a in sec.annotations if a.index not in lengths]
    v = verify(res)
    assert v["verdict"] == "FAIL" and any("shorter than lengths" in r for r in reasons(v))
