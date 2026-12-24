"""Sections read from the picture itself: small views whose short edges are lost when they are traced."""

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Polygon

from core.analysis.callout_grooves import exact_grooves
from core.analysis.picture_section import picture_materials
from core.models.drawing import Page
from core.models.recipe import ProfileSegment

PX = 0.0635


def drawn(walls, width=5, size=(900, 900)):
    """Bold outlines with thin hatching, in pixels"""
    im = Image.new("L", size, 255)
    d = ImageDraw.Draw(im)
    for w in walls:
        area = Polygon(w).buffer(-1)
        for c in range(-900, 900, 26):
            hit = area.intersection(LineString([(0, c), (900, c + 900)]))
            for g in getattr(hit, "geoms", [hit]):
                if g.length > 3:
                    d.line([*g.coords[0], *g.coords[-1]], fill=0, width=1)
        d.line([*w, w[0], w[1]], fill=0, width=width, joint="curve")
    page = Page(index=0, width_mm=size[0] * PX, height_mm=size[1] * PX, scanned=True)
    page._grey = (np.asarray(im), PX)
    return page


def test_both_halves_with_their_slants_and_steps():
    upper = [(200, 100), (360, 100), (360, 200), (340, 220), (300, 220), (300, 270), (200, 270)]
    lower = [(x, 800 - y) for x, y in upper]
    got = picture_materials(drawn([upper, lower]))
    assert len(got) == 2
    want = Polygon([(x * PX, y * PX) for x, y in upper])
    best = max(got, key=lambda p: p.intersection(want).area)
    assert best.symmetric_difference(want).area < 0.02 * want.area
    assert best.exterior.hausdorff_distance(want.exterior) < 2.5 * PX


def test_a_round_corner_is_not_taken_for_a_bevel():
    r = 24
    turn = [(340 - r + r * math.cos(a), 120 + r - r * math.sin(a)) for a in np.radians(np.arange(0, 91, 6))]
    upper = [(200, 120), *turn[::-1], (340, 280), (200, 280)]
    got = picture_materials(drawn([upper, [(x, 800 - y) for x, y in upper]]))
    want = Polygon([(x * PX, y * PX) for x, y in upper])
    best = max(got, key=lambda p: p.intersection(want).area)
    assert best.exterior.hausdorff_distance(want.exterior) < 2 * PX


def test_an_empty_or_unhatched_sheet_has_no_section():
    page = drawn([])
    assert picture_materials(page) == []
    page._grey = None
    assert picture_materials(page) == []


def ring(top=30.0, n=24.0, pitch=2.34, count=5, deep=2.2, half=20.0):
    """Outline of a grooved ring as a scan shows it: straight flanks, flat bottoms"""
    w = deep * math.tan(math.radians(half))
    out = [(n / 2, 20.0), (n / 2, top)]
    for i in reversed(range(count)):
        z = (i - (count - 1) / 2) * pitch
        out += [(z + w + 0.2, top), (z + 0.2, top - deep), (z - 0.2, top - deep), (z - w - 0.2, top)]
    out += [(-n / 2, top), (-n / 2, 20.0)]
    segs = [ProfileSegment(kind="line", start=a, end=b) for a, b in zip(out, out[1:] + out[:1], strict=True)]
    return segs, Polygon(out)


def test_grooves_follow_their_callouts_only_when_they_are_drawn():
    half = math.radians(20)
    segs, poly = ring()
    ball, root = 1.6, 0.25
    apex = (30 - 2.2) - root / math.sin(half) + root
    over = round(2 * (apex + ball / 2 / math.sin(half)) + ball, 1)
    texts = ["4X2.34±0.03", f"OVER Ø{ball}", "40°", f"Ø{over}", "R0.25", "4XR0.2"]
    segs2, row = exact_grooves(segs, texts, poly)
    assert (row.count, row.pitch, row.root, row.edge) == (5, 2.34, 0.25, 0.2)
    built = Polygon([q for s in segs2 for q in ((s.start, s.mid) if s.mid else (s.start,))])
    assert built.is_valid and built.symmetric_difference(poly).area < 0.02 * poly.area
    for s, t in zip(segs2, segs2[1:] + segs2[:1], strict=True):
        assert s.end == pytest.approx(t.start)
    assert exact_grooves(segs, [t for t in texts if "OVER" not in t], poly) is None
    assert exact_grooves(segs, ["7X2.34", *texts[1:]], poly) is None  # another number of grooves than drawn
