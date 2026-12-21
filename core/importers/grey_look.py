"""A last look for numbers on a scan: the untouched grey picture, read straight and turned.

The first reading works on single characters and misses numbers that are crossed by lines, stand on their side or
follow a slanted dimension line.  This one is slow, so it runs only when a sheet could not be read otherwise.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from core.importers import ocr
from core.importers.second_look import clean

log = logging.getLogger(__name__)

TURNS = (0, -90, 90, -57, -45, -30, 30, 45, 57)
NUMBER = re.compile(r"\d{1,3}(?:\.\d{1,3})?")


def words_of(page) -> list[str]:
    """Rows of text found in any direction, cleaned; kept with the page once read."""
    if page._extra is None:
        page._extra = _look(*page._grey) if page._grey is not None else []
    return page._extra


def _look(gray: np.ndarray, mm: float) -> list[str]:
    f = min(300 / (25.4 / mm), 1.0)  # finer than 300 dpi reads no better
    small = Image.fromarray(gray)
    if f < 0.95:
        small = small.resize((int(small.width * f), int(small.height * f)), Image.BOX)
        mm /= f
    plain = _without_long_lines(np.asarray(small), mm)

    def one(job):
        picture, turn = job
        img = picture.rotate(turn, expand=True, fillcolor=255, resample=Image.BICUBIC) if turn else picture
        try:
            return _rows(ocr.read_words(np.asarray(img)))
        except ocr.OcrUnavailable as exc:
            log.debug("The grey picture could not be read: %s", exc)
            return []

    # the reader settles for one direction of text in a picture, so it sees the sheet in overlapping quarters
    jobs = [(q, t) for q in _quarters(small) for t in TURNS]
    jobs += [(q, t) for q in _quarters(Image.fromarray(plain)) for t in (0, -90)]
    with ThreadPoolExecutor(4) as pool:
        out = [t for rows in pool.map(one, jobs) for t in rows if re.search(r"\d", t)]
    log.info("Grey look: %d pieces of text with numbers", len(out))
    return list(dict.fromkeys(out))


def _quarters(img: Image.Image) -> list[Image.Image]:
    w, h = img.size
    parts = [(0.0, 0.58), (0.42, 1.0)]
    return [img.crop((int(a * w), int(c * h), int(b * w), int(d * h))) for a, b in parts for c, d in parts]


def _without_long_lines(gray: np.ndarray, mm: float) -> np.ndarray:
    """Numbers struck through by a dimension line are read without it."""
    ink = gray < 160
    n = max(int(9 / mm), 20)
    out = gray.copy()
    for shape in ((1, n), (n, 1)):
        line = ndi.binary_opening(ndi.binary_dilation(ink, np.ones((3, 1) if shape[0] == 1 else (1, 3))), np.ones(shape))
        out[line & ink] = 255
    return ndi.minimum_filter(out, size=2)


def _rows(words) -> list[str]:
    """Single words, and neighbours in a row joined with a space"""
    out = []
    words = sorted(words, key=lambda w: (round((w.y0 + w.y1) / 2 / max(w.y1 - w.y0, 1)), w.x0))
    for w in words:
        out.append(clean(w.text))
        h = w.y1 - w.y0
        right = [
            v for v in words if v is not w and -0.3 * h < v.x0 - w.x1 < 1.5 * h and abs((v.y0 + v.y1) - (w.y0 + w.y1)) < 0.8 * h
        ]
        if right:
            v = min(right, key=lambda v: v.x0)
            out.append(clean(w.text) + " " + clean(v.text))
    return out


def sizes_in(texts: list[str]) -> set[float]:
    """Every number that these texts may stand for; what they mean is decided by the drawn part."""
    out = set()
    for t in texts:
        for m in NUMBER.finditer(t.replace("O", "0").replace("o", "0")):
            out.add(float(m.group()))
        pair = re.fullmatch(r"\D{0,2}(\d{1,3}) (\d{2}|\d(?=±))(±.*)?", t)  # the point was lost: "72 40"
        if pair:
            out.add(float(f"{pair.group(1)}.{pair.group(2)}"))
    return {v for v in out if 0.2 <= v < 1000}
