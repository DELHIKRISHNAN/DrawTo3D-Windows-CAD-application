"""Convert every drawing of a folder and list what came out.

Each drawing is converted by a program of its own (this one, started with ``--convert-file``), so a drawing that
brings the geometry kernel down costs its own row and nothing else.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

KINDS = {".pdf", ".dxf", ".dwg", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
OUT_NAME = "DrawTo3D models"
LIST_NAME = "DrawTo3D list.csv"
PASSED, LOOK, VIEWS, WRONG, NEEDS, COPY = (
    "Passed",
    "Passed, points to check",
    "Built from the views, compare every size",
    "Model does not match, correct the sizes",
    "Needs you: enter the sizes",
    "Same file as another one",
)
ORDER = [NEEDS, WRONG, VIEWS, LOOK, PASSED, COPY]
LIMIT_S = 300


@dataclass
class Row:
    path: str
    status: str
    why: str = ""
    step: str = ""


def drawings_in(folder: str | Path) -> list[Path]:
    return sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in KINDS), key=lambda p: p.name.lower())


def convert_one(src: str, step: str, answer: str) -> int:
    """The other side: convert ``src`` and write what happened as JSON."""
    from core.pipeline import convert
    from core.validate.drawing_check import reasons

    out = {"status": NEEDS, "why": "", "step": ""}
    try:
        res = convert(src)
        verdict = res.verification["verdict"]
        loose = res.suggested and verdict == "NOT CHECKED"
        out["status"] = VIEWS if loose else {"PASS": PASSED, "PASS WITH CHECKS": LOOK}.get(verdict, WRONG)
        if loose:
            notes = res.recipe.notes[1:]  # the first one says what the result column says
        else:  # what agrees comes last
            notes = sorted(reasons(res.verification), key=lambda t: t.startswith(("Outline:", "Dimensions:")))
        out["why"] = " ".join(notes[:6])
        if out["status"] != WRONG:  # a model known to be wrong is not left lying among the good ones
            res.save_step(step)
            out["step"] = step
    except Exception as exc:  # noqa: BLE001 - every drawing gets its row
        out["why"] = str(exc) or type(exc).__name__
    Path(answer).write_text(json.dumps(out), encoding="utf-8")
    return 0


def _command() -> list[str]:
    return [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "app.main"]


def _one(src: Path, step: Path, stop) -> Row:
    if stop():
        return Row(str(src), NEEDS, "Cancelled")
    with tempfile.TemporaryDirectory(prefix="drawto3d_", ignore_cleanup_errors=True) as tmp:
        answer = Path(tmp) / "answer.json"
        run = subprocess.Popen(
            [*_command(), "--convert-file", str(src), str(step), str(answer)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=None if getattr(sys, "frozen", False) else Path(__file__).parents[1],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        end = time.monotonic() + LIMIT_S
        while run.poll() is None and time.monotonic() < end and not stop():
            time.sleep(0.1)
        if run.poll() is None:
            run.kill()
            run.wait()
            return Row(str(src), NEEDS, "Cancelled" if stop() else f"This drawing took longer than {LIMIT_S // 60} minutes.")
        try:
            got = json.loads(answer.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return Row(str(src), NEEDS, "The conversion of this drawing stopped unexpectedly.")
    return Row(str(src), got["status"], got["why"], got["step"])


def check_folder(folder: str, progress=lambda p: None, cancelled=lambda: False, at_once: int | None = None) -> list[Row]:
    """Rows for every drawing in ``folder``; the models and the list go to a folder inside it."""
    files = drawings_in(folder)
    out = Path(folder) / OUT_NAME
    out.mkdir(exist_ok=True)
    first: dict[str, Path] = {}
    jobs, copies = [], []
    names: set[str] = set()
    for p in files:
        key = hashlib.sha256(p.read_bytes()).hexdigest()
        if key in first:
            copies.append(Row(str(p), COPY, f"The same drawing as {first[key].name}."))
            continue
        first[key] = p
        name = p.stem if p.stem.lower() not in names else p.name.replace(".", "_")
        names.add(name.lower())
        jobs.append((p, out / f"{name}.step"))
    at_once = at_once or max(1, min(4, (os.cpu_count() or 2) // 3))
    rows: list[Row] = []
    with ThreadPoolExecutor(at_once) as pool:
        for r in pool.map(lambda j: _one(*j, cancelled), jobs):
            rows.append(r)
            log.info("%s: %s", Path(r.path).name, r.status)
            progress(int(100 * len(rows) / max(len(jobs), 1)))
    rows = sorted(rows + copies, key=lambda r: (ORDER.index(r.status), Path(r.path).name.lower()))
    if not cancelled():
        with open(out / LIST_NAME, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Drawing", "Result", "What to look at", "Model"])
            w.writerows([Path(r.path).name, r.status, r.why, Path(r.step).name if r.step else ""] for r in rows)
    return rows
