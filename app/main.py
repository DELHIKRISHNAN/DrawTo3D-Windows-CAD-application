"""DrawTo3D entry point: ``python -m app.main [drawing]``."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    if len(argv) == 5 and argv[1] == "--convert-file":  # one drawing of a folder: no window (app.folder_check)
        from app.folder_check import convert_one

        return convert_one(*argv[2:5])
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from app.themes import apply_theme
    from core.logging_setup import setup_logging

    log_file = setup_logging()
    app = QApplication(argv)
    app.setApplicationName("DrawTo3D")
    app.setOrganizationName("DrawTo3D")
    win = MainWindow()
    apply_theme(app, str(win.settings.value("theme", "light")))
    geom = win.settings.value("geometry")
    if geom is not None:
        win.restoreGeometry(geom)
    win.show()
    import logging

    logging.getLogger(__name__).info("Log file: %s", log_file)
    if len(argv) > 2 and argv[1] == "--self-test":
        from app.selftest import run

        return run(app, win, *argv[2:4])
    if len(argv) > 1:
        win.open_file(argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
