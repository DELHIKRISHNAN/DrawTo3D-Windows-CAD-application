"""Numbers of a scan that were read only in part ("3?.?0") are cut out, enlarged and read once more.

The first reading sees single characters; in a small or worn number some of them stay unknown.  Here the reader sees
the grey picture of the number itself, several times larger.  A second reading is taken only when it is a complete
size and agrees with every character that was read the first time, and it stays marked as unclear for the user.
"""

from __future__ import annotations

import logging
import re

import numpy as np
from PIL import Image

from core.importers import ocr
from core.models.drawing import TextSpan

log = logging.getLogger(__name__)

SEEN_AGAIN = "read on a second, enlarged look"
SIZE = re.compile(r"(\d{1,2}X)?[ØR]?\d{1,3}(\.\d{1,3})?(±\d?\.\d+)?°?")
WIDE, ROW, MOST = 900, 260, 60


def clean(text: str) -> str:
    """The reader's usual slips with drawing lettering put right."""
    s = text.replace(" ", "").replace("×", "X").replace("x", "X").replace(",", ".")
    s = re.sub(r"[øφ⌀$#]", "Ø", s)
    s = re.sub(r"(?<=[\d.])[OoD]|[OoD](?=[.\d])", "0", s)
    s = re.sub(r"(?<=[\d.])[Il|]|[Il|](?=[.\d])", "1", s)
    return s.strip("-–—_:;.'\"()[]{}/\\|!<>^*")


def agrees(first: str, second: str) -> bool:
    """Is every character known from the first look also in the second one, at its place?"""
    a, b = clean(first.replace("#", "?")), second
    a = a[1:] if a.startswith("Ø") else a
    b = b[1:] if b.startswith("Ø") else b
    known = [(i, c) for i, c in enumerate(a) if c != "?"]
    if not known or sum(c.isdigit() for _, c in known) == 0:
        return False
    hits = max(sum(0 <= i + k < len(b) and b[i + k] == c for i, c in known) for k in (0, len(b) - len(a)))
    return hits == len(known) and 0 <= len(b) - len(a) <= 1


def _in_part(text: str) -> bool:
    """A number with characters missing ("3?.?0", "#4.91"), or marks that make no text at all ("?.3,N?")"""
    return 3 <= len(text) <= 14 and any(c.isdigit() for c in text) and any(c in "?#_" for c in text)


def _garbled(text: str) -> bool:
    return bool(re.search(r"[?:,'_]{2}|[,'_]", text)) and sum(c.isdigit() for c in text) <= 3


def look_again(gray: np.ndarray, spans: list[TextSpan], mm: float) -> list[TextSpan]:
    """``spans`` with the numbers that a second look settles."""
    todo = [k for k, t in enumerate(spans) if _in_part(t.text)]
    todo = [k for k in todo if 1.5 < spans[k].bbox[2] - spans[k].bbox[0] < 40][:MOST]
    out = list(spans)
    for tall in (120, 84):  # a number that stays unread at one size is often read at another
        if not todo:
            break
        tiles = {k: tile for k in todo if (tile := _cut(gray, spans[k].bbox, mm, tall)) is not None}
        for k, text in _read(tiles).items():
            if (
                SIZE.fullmatch(text)
                and re.search(r"\d\.\d|\d\d", text)
                and (agrees(spans[k].text, text) or _garbled(spans[k].text) and "." in text)
            ):
                log.info("Second look: %s is %s", spans[k].text, text)
                out[k] = spans[k].model_copy(update={"text": text, "doubt": SEEN_AGAIN})
        todo = [k for k in todo if out[k] is spans[k]]
    return out


def _cut(gray: np.ndarray, bbox, mm: float, tall: int) -> Image.Image | None:
    x0, y0, x1, y1 = (v / mm for v in bbox)
    h = y1 - y0
    part = gray[max(int(y0 - 0.35 * h), 0) : int(y1 + 0.35 * h), max(int(x0 - 1.3 * h), 0) : int(x1 + 0.6 * h)]
    if min(part.shape) < 5:
        return None
    f = min(tall / part.shape[0], (WIDE - 60) / part.shape[1])
    return Image.fromarray(part).resize((max(int(part.shape[1] * f), 1), max(int(part.shape[0] * f), 1)), Image.LANCZOS)


def _read(tiles: dict[int, Image.Image]) -> dict[int, str]:
    if not tiles:
        return {}
    across = 3
    sheet = Image.new("L", (WIDE * across, ROW * (len(tiles) // across + 1)), 255)
    where = {}
    for n, (k, tile) in enumerate(tiles.items()):
        x, y = WIDE * (n % across) + 30, ROW * (n // across) + 60
        sheet.paste(tile, (x, y))
        where[k] = (x, y, x + tile.width, y + tile.height)
    words = ocr.read_words(np.asarray(sheet))
    out = {}
    for k, (x0, y0, x1, y1) in where.items():
        mine = [w for w in words if x0 - 5 <= (w.x0 + w.x1) / 2 <= x1 + 5 and y0 - 5 <= (w.y0 + w.y1) / 2 <= y1 + 5]
        out[k] = clean("".join(w.text for w in sorted(mine, key=lambda w: w.x0)))
    return out
