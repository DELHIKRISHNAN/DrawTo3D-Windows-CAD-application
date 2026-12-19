"""Scanned sheets: pictures inside a PDF, and picture files."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, UnidentifiedImageError

from core.models.drawing import DrawingDocument, Page, SourceKind

log = logging.getLogger(__name__)
MAX_PX = 13000  # keeps the memory needed for a large sheet below about 2 GB
BEST_DPI = 400
SCAN_NOTE = (
    "This is a scanned drawing: its lines and numbers were recovered from the picture. "
    "Compare the numbers in the list with the sheet before you use the model."
)


def is_scan(page: pymupdf.Page, n_segments: int) -> bool:
    """A picture fills the sheet and (almost) nothing is drawn on top of it."""
    if n_segments > 60:
        return False
    area = abs(page.rect)
    covered = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    return covered > 0.4 * area


def _gray(page: pymupdf.Page, dpi: float) -> np.ndarray:
    pix = page.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, : pix.width].copy()


def _dpi(page: pymupdf.Page) -> int:
    return int(min(BEST_DPI, MAX_PX * 72 / max(page.rect.width, page.rect.height)))


def read_pdf_page(page: pymupdf.Page, index: int, cancelled=lambda: False) -> tuple[Page, list[str]]:
    from core.importers.raster import read_page

    dpi = _dpi(page)
    got, warnings = read_page(_gray(page, dpi), 25.4 / dpi, index, cancelled=cancelled)
    return got, [SCAN_NOTE, *_sharpness(page), *warnings]


def read_pdf_text(page: pymupdf.Page, index: int) -> list:
    """Text of a vector sheet whose lettering is drawn as lines."""
    from core.importers.raster import read_page

    dpi = _dpi(page)
    return read_page(_gray(page, dpi), 25.4 / dpi, index, text_only=True)[0].texts


def _sharpness(page: pymupdf.Page) -> list[str]:
    best = max((72 * i["width"] / max(pymupdf.Rect(i["bbox"]).width, 1) for i in page.get_image_info()), default=0)
    return _too_coarse(best)


def _too_coarse(dpi: float) -> list[str]:
    if dpi >= 190:
        return []
    return [f"The scan is coarse ({dpi:.0f} dpi). Numbers may be misread; 300 dpi or more is recommended."]


def import_picture(path: str | Path, progress=None, cancelled=None) -> DrawingDocument:
    from core.importers.raster import read_page

    Image.MAX_IMAGE_PIXELS = 400_000_000
    try:
        opened = Image.open(path)
    except UnidentifiedImageError as exc:
        raise ValueError(f"{Path(path).name} is not a picture, or it is damaged.") from exc
    with opened as im:
        dpi = im.info.get("dpi", (0, 0))[0]
        im = im.convert("RGBA") if im.mode in ("P", "LA", "PA") else im
        if im.mode == "RGBA":  # transparent means paper
            paper = Image.new("RGBA", im.size, "white")
            im = Image.alpha_composite(paper, im)
        im = im.convert("L")
        warnings = [SCAN_NOTE]
        dpi = float(dpi or 0)
        if not 70 <= dpi <= 2400:
            dpi = 300.0
            warnings.append("The picture does not say its resolution; 300 dpi was assumed. The printed sizes set the scale.")
        else:
            warnings += _too_coarse(dpi)
        f = min(1.0, MAX_PX / max(im.size), BEST_DPI / dpi if dpi > 1.4 * BEST_DPI else 1.0)
        if dpi < 250:
            f = min(300 / dpi, MAX_PX / max(im.size))
        if f != 1.0:
            im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS if f > 1 else Image.BICUBIC)
        gray = np.asarray(im).copy()
    if progress:
        progress(20)
    page, more = read_page(gray, 25.4 / (dpi * f), 0, cancelled=cancelled or (lambda: False))
    if progress:
        progress(100)
    return DrawingDocument(source_path=str(path), source_kind=SourceKind.RASTER, pages=[page], import_warnings=warnings + more)
