"""Background jobs: every long task runs in a QThread so the UI never freezes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot

log = logging.getLogger(__name__)


class JobCancelled(Exception):
    pass


class Worker(QObject):
    """Runs ``fn(*args, progress=..., cancelled=...)`` in a worker thread."""

    progress = Signal(int)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn: Callable[..., Any], *args: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @Slot()
    def run(self) -> None:
        try:
            result = self._fn(*self._args, progress=self.progress.emit, cancelled=lambda: self._cancel)
        except Exception as exc:  # noqa: BLE001 - every failure is reported to the UI
            if self._cancel or type(exc).__name__ in ("ImportCancelled", "JobCancelled"):
                self.cancelled.emit()
            else:
                log.exception("Background job failed")
                self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished.emit(result)


class Job:
    """Owns a thread + worker pair and cleans both up when done."""

    def __init__(self, fn: Callable[..., Any], *args: Any) -> None:
        self.thread = QThread()
        self.worker = Worker(fn, *args)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        for sig in (self.worker.finished, self.worker.failed, self.worker.cancelled):
            sig.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self.worker.cancel()
