"""Regenerate the README screenshots: python -m tools.screenshots"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QCoreApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.main_window import MainWindow  # noqa: E402
from app.themes import apply_theme  # noqa: E402
from core.logging_setup import setup_logging  # noqa: E402
from tests.sample_drawings import make_sample_dxf, make_sample_pdf  # noqa: E402


def _window(app: QApplication, theme: str, drawing: Path) -> MainWindow:
    apply_theme(app, theme)
    w = MainWindow()
    w.resize(1600, 950)
    w.show()
    w.open_file(str(drawing), blocking=True)
    app.processEvents()
    w.drawing_view.fit()
    app.processEvents()
    return w


def main() -> None:
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    data = ROOT / "tests" / "data"
    data.mkdir(exist_ok=True)
    pdf, dxf = make_sample_pdf(data / "sample_bush.pdf"), make_sample_dxf(data / "sample_bush.dxf")
    setup_logging()
    app = QApplication.instance() or QApplication([])
    QCoreApplication.setOrganizationName("DrawTo3D-screenshots")

    w = _window(app, "light", pdf)
    w.grab().save(str(out / "m1_pdf_light.png"))
    # Zoom into the title block and select the drawing-number value
    page = w.document.pages[0]
    idx = next(i for i, t in enumerate(page.texts) if t.text == "DT3-0042")
    w.drawing_view.resetTransform()
    w.drawing_view.scale(6, 6)
    w._on_span_clicked(idx)
    app.processEvents()
    w.grab().save(str(out / "m1_titleblock_zoom.png"))
    w.close()

    w = _window(app, "dark", dxf)
    w.grab().save(str(out / "m1_dxf_dark.png"))
    w.close()
    for f in sorted(out.glob("m1_*.png")):
        print(f)


if __name__ == "__main__":
    main()
