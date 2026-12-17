"""Synthetic drawings for tests and demos (vector PDF and DXF).

These are deliberately simple M1 fixtures (a bush: front view + end view + title
block). The CadQuery-generated ground-truth drawings required for M3/M5 come later.
"""

from __future__ import annotations

from pathlib import Path

import ezdxf
import pymupdf as fitz

MM = 72.0 / 25.4  # PDF points per mm
# ezdxf's "EZDXF" style is metres-based (dimlfac 100, 0.25 text); force plain mm
DIM_MM = {"dimlfac": 1.0, "dimtxt": 3.5, "dimasz": 2.5, "dimexe": 1.25, "dimexo": 0.6, "dimgap": 0.6}


def _p(x: float, y: float) -> fitz.Point:
    return fitz.Point(x * MM, y * MM)


def make_sample_pdf(
    path: str | Path, *, projection: str = "THIRD ANGLE PROJECTION", units_line: str = "DIMENSIONS ARE IN MILLIMETERS"
) -> Path:
    """A3 landscape bush drawing with a filled-in title block."""
    path = Path(path)
    doc = fitz.open()
    page = doc.new_page(width=420 * MM, height=297 * MM)
    sh = page.new_shape()
    # Border and title block frame
    sh.draw_rect(fitz.Rect(_p(10, 10), _p(410, 287)))
    sh.draw_rect(fitz.Rect(_p(250, 237), _p(410, 287)))
    for y in (247, 257, 267, 277):
        sh.draw_line(_p(250, y), _p(410, y))
    sh.draw_line(_p(330, 237), _p(330, 287))
    sh.finish(color=(0, 0, 0), width=0.5)

    # Front view of a bush: outer Ø40 × 30 long, bore Ø20 (hidden lines dashed)
    sh.draw_rect(fitz.Rect(_p(80, 100), _p(110, 140)))
    sh.finish(color=(0, 0, 0), width=0.7)
    sh.draw_line(_p(80, 110), _p(110, 110))
    sh.draw_line(_p(80, 130), _p(110, 130))
    sh.finish(color=(0, 0, 0), width=0.35, dashes="[2 1] 0")
    # End view: two circles
    sh.draw_circle(_p(180, 120), 20 * MM)
    sh.draw_circle(_p(180, 120), 10 * MM)
    sh.finish(color=(0, 0, 0), width=0.7)
    # A dimension line with an arrow-ish tick
    sh.draw_line(_p(80, 150), _p(110, 150))
    sh.finish(color=(0, 0, 0), width=0.25)
    sh.commit()

    def text(x, y, s, size=3.5, rotate=0):
        page.insert_text(_p(x, y), s, fontsize=size * MM, fontname="helv", rotate=rotate)

    text(90, 155, "30")
    text(60, 125, "Ø40", rotate=90)
    text(187, 105, "Ø20.00")
    text(200, 112, "20.02", size=2.5)
    text(200, 115, "20.00", size=2.5)
    text(30, 255, "UNLESS OTHERWISE SPECIFIED:", size=2.5)
    text(30, 260, units_line, size=2.5)
    text(30, 265, "TOLERANCES: X.X ±0.1   X.XX ±0.05", size=2.5)
    text(30, 270, "ANGULAR ±0.5°", size=2.5)
    text(30, 275, projection, size=2.5)
    text(30, 282, "CONFIDENTIAL - PROPERTY OF ACME", size=2.5)
    # Title block: label in left cell, value in right cell
    text(252, 244, "TITLE:", size=3)
    text(332, 244, "GUIDE BUSH", size=3)
    text(252, 254, "DWG NO.", size=3)
    text(332, 254, "DT3-0042", size=3)
    text(252, 264, "REV", size=3)
    text(332, 264, "B", size=3)
    text(252, 274, "MATERIAL: STEEL C45", size=3)
    text(332, 274, "SCALE 1:2", size=3)
    text(252, 284, "MASS: 0.190 kg", size=3)
    text(332, 284, "SHEET 1 OF 1", size=3)
    doc.save(path)
    doc.close()
    return path


def make_sample_dxf(path: str | Path, insunits: int = 4) -> Path:
    path = Path(path)
    doc = ezdxf.new("R2018", setup=True)
    doc.header["$INSUNITS"] = insunits
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (30, 0), (30, 40), (0, 40)], close=True)
    msp.add_line((0, 10), (30, 10), dxfattribs={"linetype": "DASHED"})
    msp.add_circle((80, 20), 20)
    msp.add_arc((80, 20), 10, 0, 180)
    msp.add_text("TITLE: DXF BUSH", height=3.5).set_placement((0, -20))
    msp.add_text("SCALE 1:1", height=3.5).set_placement((0, -26))
    msp.add_text("DIMENSIONS IN MM", height=2.5).set_placement((0, -32))
    dim = msp.add_linear_dim(base=(0, 50), p1=(0, 40), p2=(30, 40), dimstyle="EZDXF", override=DIM_MM)
    dim.render()
    dim2 = msp.add_linear_dim(base=(-10, 0), p1=(0, 0), p2=(0, 40), angle=90, text="40 ±0.1", dimstyle="EZDXF", override=DIM_MM)
    dim2.render()
    doc.saveas(path)
    return path


if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    print(make_sample_pdf(out / "sample_bush.pdf"))
    print(make_sample_dxf(out / "sample_bush.dxf"))


# --------------------------------------------------------------------------- section drawing
# Flanged bush, drawn as a full section at 1:1 (axis horizontal), with stacked limits,
# a Ø±tolerance, a chamfer callout and a radius callout. Ground truth half profile (z, r):
SECTION_TRUTH = {
    "od_flange": 50.0,  # Ø50 ±0.1  -> r 25
    "od_body": 40.0,  # 40.1 / 39.9 -> r 20
    "bore": 20.0,  # Ø20 ±0.05 -> r 10
    "length": 30.0,  # 30.2 / 29.8
    "flange": 6.0,  # 6
    "chamfer": 0.5,  # 2X 0.5 X 45°  (flange OD corner, body end corner)
    "fillet": 1.0,  # R1 at the flange / body inner corner
}


def make_section_pdf(path: str | Path, distort: float = 1.0) -> Path:
    """Synthetic dimensioned section drawing (A4 landscape, 1:1, third angle).

    ``distort`` draws the geometry slightly off scale (as real drawings sometimes are):
    the dimensions, not the drawn lines, must then decide the model.
    """
    import math

    doc = fitz.open()
    page = doc.new_page(width=297 * MM, height=210 * MM)
    cx, ay = 150.0, 105.0  # z = 0 at x = cx, axis at y = ay
    T = SECTION_TRUTH
    zl, zr = -T["length"] / 2, T["length"] / 2
    zf = zl + T["flange"]
    rF, rB, rb, c, f = T["od_flange"] / 2, T["od_body"] / 2, T["bore"] / 2, T["chamfer"], T["fillet"]

    def P(z, r, sign=1):
        return _p(cx + z * distort, ay - sign * r * distort)

    heavy = page.new_shape()
    for sg in (1, -1):
        # material loop of this half: flange OD with chamfer at z=zl, body OD, chamfer at zr
        pts = [(zl, rb), (zl, rF - c), (zl + c, rF), (zf, rF), (zf, rB + f)]
        heavy.draw_polyline([P(z, r, sg) for z, r in pts])
        # fillet arc (zf, rB+f) -> (zf+f, rB), centre (zf+f, rB+f)
        arc = [(zf + f - f * math.cos(t), rB + f - f * math.sin(t)) for t in [k * (math.pi / 2) / 16 for k in range(17)]]
        heavy.draw_polyline([P(z, r, sg) for z, r in arc])
        heavy.draw_polyline([P(z, r, sg) for z, r in [(zf + f, rB), (zr - c, rB), (zr, rB - c), (zr, rb)]])
        heavy.draw_line(P(zl, rb, sg), P(zr, rb, sg))
    # bore seen through the section: end-face edges run across the axis
    heavy.draw_line(P(zl, rb), P(zl, -rb))
    heavy.draw_line(P(zr, rb), P(zr, -rb))
    heavy.finish(width=0.5 * MM, color=(0, 0, 0), closePath=False)
    heavy.commit()

    thin = page.new_shape()
    thin.draw_line(_p(cx - 25, ay), _p(cx + 25, ay))  # centre line
    thin.draw_rect(fitz.Rect(10 * MM, 10 * MM, 287 * MM, 200 * MM))
    thin.finish(width=0.18 * MM, color=(0, 0, 0))
    thin.commit()

    def text(x, y, s, size=3.5):
        page.insert_text(_p(x, y), s, fontsize=size * MM, fontname="helv")

    text(cx - 60, ay - 30, "Ø50±0.1")
    text(cx + 30, ay - 25, "Ø40.1")
    text(cx + 30, ay - 21.5, "39.9")
    text(cx + 30, ay - 8, "Ø20±0.05")
    text(cx - 6, ay - 40, "30.2")
    text(cx - 6, ay - 36.5, "29.8")
    text(cx - 30, ay - 40, "6")
    text(cx + 25, ay + 32, "2X 0.5 X 45°")
    text(cx - 5, ay + 40, "R1")
    text(cx - 10, ay + 50, "SECT A-A", 5)
    text(200, 190, "MATERIAL: ALUMINIUM 6061")
    text(200, 195, "SCALE 1:1")
    doc.save(str(path))
    doc.close()
    return Path(path)
