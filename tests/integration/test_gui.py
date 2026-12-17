"""GUI smoke tests (offscreen Qt)."""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    QCoreApplication.setOrganizationName("DrawTo3D-tests")
    yield app


def test_main_window_loads_pdf_in_background(qapp, sample_pdf):
    from app.main_window import MainWindow
    from core.models.drawing import Projection

    win = MainWindow()
    win.show()
    win.open_file(str(sample_pdf))
    loop = QEventLoop()
    QTimer.singleShot(10000, loop.quit)
    timer = QTimer()
    timer.timeout.connect(lambda: loop.quit() if win.document is not None and win._job is None else None)
    timer.start(20)
    loop.exec()
    assert win.document is not None, "import did not finish"
    assert win.projection_combo.currentData() == Projection.THIRD_ANGLE
    assert win.tree.topLevelItemCount() == 1
    assert len(win.drawing_view.scene().items()) > 10
    win.close()


def test_main_window_dxf_dimension_table(qapp, sample_dxf):
    from app.main_window import MainWindow

    win = MainWindow()
    win.open_file(str(sample_dxf), blocking=True)
    assert win.dim_table.rowCount() == 2
    win.close()
