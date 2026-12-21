"""The list after a folder of drawings was converted."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.folder_check import COPY, LOOK, NEEDS, ORDER, OUT_NAME, PASSED, VIEWS, WRONG, Row

COLOURS = {PASSED: "#2e9e4f", LOOK: "#b7791f", VIEWS: "#c2410c", WRONG: "#c81e1e", NEEDS: "#c81e1e", COPY: "#8a94a3"}


class FolderDialog(QDialog):
    """``chosen`` is the drawing to open when the dialog was accepted."""

    def __init__(self, folder: str, rows: list[Row], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Drawings in {Path(folder).name}")
        self.resize(1080, 640)
        self.rows, self.chosen = rows, ""
        count = Counter(r.status for r in rows)
        made = sum(bool(r.step) for r in rows)
        head = QLabel(
            f"<b>{made} models from {len(rows) - count[COPY]} drawings.</b> "
            + " &nbsp; ".join(f"<span style='color:{COLOURS[s]}'>{count[s]} {s}</span>" for s in ORDER if count[s])
            + "<br>Double-click a row to open its drawing."
        )
        head.setWordWrap(True)
        self.table = QTableWidget(len(rows), 3)
        self.table.setHorizontalHeaderLabels(["Drawing", "Result", "What to look at"])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.verticalHeader().setVisible(False)
        for r, row in enumerate(rows):
            for c, text in enumerate((Path(row.path).name, row.status, row.why)):
                item = QTableWidgetItem(text)
                item.setToolTip(f"<p>{text.replace('<', '&lt;')}</p>")
                item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                if c == 1:
                    item.setForeground(QColor(COLOURS[row.status]))
                self.table.setItem(r, c, item)
        self.table.setColumnWidth(0, 300)
        self.table.setColumnWidth(1, 280)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(self._open)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        models = QPushButton("Open the folder with the models")
        models.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(folder) / OUT_NAME))))
        buttons.addButton(models, QDialogButtonBox.ActionRole)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        for w in (head, self.table, buttons):
            lay.addWidget(w)

    def _open(self, row: int, _column: int) -> None:
        self.chosen = self.rows[row].path
        self.accept()
