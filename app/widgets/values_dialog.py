"""Table of the sizes the drawing leaves open: accept the suggestion or enter your own."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.choices import OpenSizes, Question, ValueNotAllowed, num, parse_value

COLUMNS = ["On the drawing", "Allowed (mm)", "Suggested", "Why", "Quick choice", "Your value", "Confirm"]
C_CHOICE, C_VALUE, C_CONFIRM = 4, 5, 6
OWN = "Your own"


class _Combo(QComboBox):
    def wheelEvent(self, event) -> None:  # noqa: N802 - scrolling the table must not change a size
        event.ignore()


class _Confirm(QPushButton):
    """A button that stays pressed: "Confirm" -> "Confirmed ✓"."""

    def __init__(self) -> None:
        super().__init__()
        self.setCheckable(True)
        self.setAutoDefault(False)
        self.toggled.connect(self._label)
        self._label(False)

    def _label(self, on: bool) -> None:
        self.setText("Confirmed ✓" if on else "Confirm")
        color = "#2e9e4f" if on else "#d97706"
        back = "#2e9e4f; color:white" if on else f"transparent; color:{color}"
        self.setStyleSheet(f"border:2px solid {color}; border-radius:4px; padding:3px; font-weight:600; background:{back};")


class ValuesDialog(QDialog):
    """``values()`` maps Question.key to the size to build."""

    def __init__(self, questions: list[Question], previous: dict[str, float] | None = None, parent=None) -> None:
        super().__init__(parent)
        self.questions = questions if isinstance(questions, OpenSizes) else OpenSizes(questions)
        self._fixed: list[str] = []  # sizes the user set, oldest first; the others may follow them
        self._conflict: str | None = None
        self._moved: set[int] = set()
        self.setWindowTitle("Choose the sizes to build")
        self.resize(1120, min(820, 250 + 42 * len(questions)))
        previous = previous or {}

        intro = QLabel(
            "The drawing allows a range for these sizes. The suggested value comes from the drawing itself; "
            "it cannot know your fit or process, so change it where that matters."
        )
        intro.setWordWrap(True)
        self.table = QTableWidget(len(questions), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.setWordWrap(True)
        self.edits: list[QLineEdit] = []
        self.combos: list[QComboBox] = []
        self.ticks: list[_Confirm | None] = []
        for r, q in enumerate(questions):
            for c, text in enumerate((q.text, q.allowed, num(q.suggested), q.why)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(r, c, item)
            old = previous.get(q.key)
            known = old is not None and q.problem(old) is None
            combo = _Combo()
            for name, v in q.options:
                combo.addItem(f"{name}  {num(v)}", v)
            combo.addItem(OWN, None)
            edit = QLineEdit(num(old if known else q.suggested))
            edit.setAccessibleName(f"Value for {q.text}")
            self.table.setCellWidget(r, C_CHOICE, combo)
            self.table.setCellWidget(r, C_VALUE, edit)
            tick = None
            if q.must_confirm:
                tick = _Confirm()
                tick.setChecked(known)
                tick.setToolTip("The drawing is not clear about this size, so please confirm it.")
                holder = QWidget()
                row = QHBoxLayout(holder)
                row.setContentsMargins(6, 0, 6, 0)
                row.addWidget(tick)
                self.table.setCellWidget(r, C_CONFIRM, holder)
                tick.toggled.connect(self._refresh)
            self.combos.append(combo)
            self.edits.append(edit)
            self.ticks.append(tick)
            combo.activated.connect(lambda _i, r=r: self._picked(r))
            edit.textChanged.connect(lambda _t, r=r: self._typed(r))
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeToContents)
        head.setSectionResizeMode(3, QHeaderView.Stretch)
        for c, w in ((C_CHOICE, 150), (C_VALUE, 100), (C_CONFIRM, 130)):
            head.setSectionResizeMode(c, QHeaderView.Fixed)
            self.table.setColumnWidth(c, w)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.reset_btn = QPushButton("Use all suggestions")
        self.reset_btn.setAutoDefault(False)
        self.reset_btn.clicked.connect(self.use_suggestions)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Build the model")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.addWidget(self.reset_btn)
        bottom.addStretch(1)
        bottom.addWidget(self.buttons)
        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.status)
        lay.addLayout(bottom)
        self._base = self.values()
        for r in range(len(questions)):
            self._show_choice(r)
        self._settle()

    # ------------------------------------------------------------- state
    def _value(self, r: int) -> tuple[float | None, str | None]:
        try:
            v = parse_value(self.edits[r].text())
        except ValueError:
            return None, "enter a number"
        return v, self.questions[r].problem(v)

    def values(self) -> dict[str, float]:
        return {q.key: self._value(r)[0] for r, q in enumerate(self.questions)}

    def use_suggestions(self) -> None:
        """Back to the suggested sizes.  Ticks stay: confirming is the user's own act."""
        self._fixed = []
        self._base = {q.key: q.suggested for q in self.questions}
        for r, q in enumerate(self.questions):
            self._write(r, q.suggested)
        self._settle()

    def _picked(self, r: int) -> None:
        v = self.combos[r].currentData()
        if v is None:
            self.edits[r].setFocus()
            self.edits[r].selectAll()
        else:
            self.edits[r].setText(num(v))

    def _typed(self, r: int) -> None:
        self._untick(r)
        key = self.questions[r].key
        self._fixed = [k for k in self._fixed if k != key] + [key]
        self._show_choice(r)
        self._settle()

    def _untick(self, r: int) -> None:
        if self.ticks[r] is not None:
            self.ticks[r].setChecked(False)  # a new size needs a new confirmation

    def _write(self, r: int, v: float) -> None:
        """Set a size without making it the user's own choice."""
        if self._value(r)[0] is not None and abs(self._value(r)[0] - v) < 1e-9:
            return
        self.edits[r].blockSignals(True)
        self.edits[r].setText(num(v))
        self.edits[r].blockSignals(False)
        self._untick(r)
        self._show_choice(r)

    def _settle(self) -> None:
        """Let the linked widths follow the user's sizes."""
        self._conflict = None
        row = {q.key: r for r, q in enumerate(self.questions)}
        if all(self._value(row[k])[1] is None for k in self._fixed):
            fixed = {k: self._value(row[k])[0] for k in self._fixed}
            try:
                fitted = self.questions.fit(self._base, fixed, self._fixed[-1] if self._fixed else None)
            except ValueNotAllowed as exc:
                self._conflict = str(exc)
            else:
                self._moved = set()
                for k, v in fitted.items():
                    if k not in fixed:
                        self._write(row[k], v)
                        if abs(v - self._base[k]) > 1e-9:
                            self._moved.add(row[k])
        self._refresh()

    def _show_choice(self, r: int) -> None:
        v, _ = self._value(r)
        options = self.questions[r].options
        self.combos[r].setCurrentIndex(
            next((i for i, (_, o) in enumerate(options) if v is not None and abs(o - v) < 1e-6), len(options))
        )

    def _refresh(self) -> None:
        wrong, open_ = [], 0
        for r, q in enumerate(self.questions):
            _, why = self._value(r)
            edit = self.edits[r]
            moved = r in self._moved and not self._conflict
            edit.setStyleSheet("border: 2px solid #d03b3b;" if why else "border: 2px solid #2a6fdb;" if moved else "")
            edit.setToolTip(why or ("Adjusted so that the widths add up. " if moved else "") + f"Allowed: {q.allowed}")
            if why:
                wrong.append(f"{q.text}: {why}")
            elif self.ticks[r] is not None and not self.ticks[r].isChecked():
                open_ += 1
        if wrong:
            self.status.setText("Not allowed by the drawing – " + ";  ".join(wrong) + ".")
            self.status.setStyleSheet("color:#d03b3b; font-weight:600;")
        elif self._conflict:
            self.status.setText(f"These sizes cannot be built together – {self._conflict}.")
            self.status.setStyleSheet("color:#d03b3b; font-weight:600;")
        elif open_:
            self.status.setText(f"{open_} size(s) at the top are unclear on the sheet. Press “Confirm” beside each to continue.")
            self.status.setStyleSheet("color:#d97706; font-weight:600;")
        else:
            moved = ", ".join(f"{self.questions[r].text} to {self.edits[r].text()}" for r in sorted(self._moved))
            self.status.setText(
                "All sizes are within the drawing's limits."
                + (f" Adjusted so that the widths add up (blue): {moved}." if moved else "")
            )
            self.status.setStyleSheet("color:#2e9e4f;")
        self.ok.setEnabled(not wrong and not open_ and not self._conflict)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Enter in a value field must not start the build
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not self.ok.hasFocus():
            self.focusNextChild()
            return
        super().keyPressEvent(event)
