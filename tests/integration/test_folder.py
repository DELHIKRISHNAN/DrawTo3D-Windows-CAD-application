"""A whole folder in one go: every drawing gets a row, copies are not converted twice."""

import csv
import shutil

import pytest

from app import folder_check as fc
from tests.integration.test_suggested_part import make_offset_disc


@pytest.fixture
def folder(tmp_path):
    make_offset_disc(tmp_path / "disc.pdf")
    shutil.copy(tmp_path / "disc.pdf", tmp_path / "disc copy.pdf")
    (tmp_path / "broken.pdf").write_bytes(b"no drawing at all")
    (tmp_path / "notes.txt").write_text("not a drawing")
    return tmp_path


def test_every_drawing_of_a_folder_gets_its_row(folder):
    seen = []
    rows = {r.path.split("\\")[-1]: r for r in fc.check_folder(str(folder), progress=seen.append)}
    assert set(rows) == {"disc.pdf", "disc copy.pdf", "broken.pdf"}
    assert sorted(r.status for r in rows.values() if "disc" in r.path) == sorted([fc.VIEWS, fc.COPY])
    assert rows["broken.pdf"].status == fc.NEEDS and rows["broken.pdf"].why and not rows["broken.pdf"].step
    out = folder / fc.OUT_NAME
    assert len(list(out.glob("*.step"))) == 1 and seen[-1] == 100
    with open(out / fc.LIST_NAME, encoding="utf-8-sig") as f:
        assert len(list(csv.reader(f))) == 4


def test_a_cancelled_folder_stops_at_once(folder):
    rows = fc.check_folder(str(folder), cancelled=lambda: True)
    assert not any(r.step for r in rows) and not (folder / fc.OUT_NAME / fc.LIST_NAME).exists()


def test_the_list_opens_a_drawing(qapp):
    from app.widgets.folder_dialog import FolderDialog

    dlg = FolderDialog("x", [fc.Row("x/a.pdf", fc.NEEDS, "a <b> c"), fc.Row("x/b.pdf", fc.PASSED, "", "b.step")])
    dlg._open(1, 0)
    assert dlg.chosen == "x/b.pdf" and dlg.table.rowCount() == 2
