"""``DrawTo3D.exe --self-test OUTDIR [drawing]``: proves that an installed copy works.

Opens the real window, converts a drawing (default: the bundled sample), saves the STEP file,
report and a picture of the 3D view, writes ``selftest.json`` and exits (0 = everything worked).
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def sample_drawing() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    for p in (base / "samples" / "sample_flanged_bush.pdf", base / "tests" / "data" / "sample_flanged_bush.pdf"):
        if p.exists():
            return p
    raise FileNotFoundError("sample_flanged_bush.pdf is missing from this copy")


def run(app, win, out_dir: str, drawing: str | None = None) -> int:
    from PySide6.QtWidgets import QMessageBox

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"ok": False, "frozen": bool(getattr(sys, "frozen", False))}
    for name in ("information", "warning", "critical"):  # nobody is there to press OK
        setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    try:
        src = Path(drawing) if drawing else sample_drawing()
        win.open_file(str(src), blocking=True)
        win.convert_file(str(src), str(out / "selftest.step"), blocking=True)
        app.processEvents()
        res, view = win.last_conversion, win.model_view
        result.update(
            verdict=res.verification["verdict"],
            volume_mm3=res.checks["volume_mm3"],
            mass_kg=res.checks.get("mass_kg"),
            step_bytes=(out / "selftest.step").stat().st_size,
            dimensions_shown=len(view._layout.shapes) if view._layout else 0,
            view_3d=view.plotter is not None,
        )
        if view.plotter is not None:
            view.plotter.screenshot(str(out / "selftest_3d.png"))
        win.grab().save(str(out / "selftest_window.png"))
        result["ok"] = result["verdict"] in ("PASS", "PASS WITH CHECKS") and result["view_3d"]
    except Exception:  # noqa: BLE001 - the report must be written whatever happens
        result["error"] = traceback.format_exc()
    (out / "selftest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    win.close()
    return 0 if result["ok"] else 1
