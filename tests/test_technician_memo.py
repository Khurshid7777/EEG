"""Increment 205: one page for the person who records the EEG. Its marker words must be the ones the program recognises."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
docx = pytest.importorskip("docx")
import technician_memo as memo  # noqa: E402

from neurolens.contracts.signal import Marker  # noqa: E402
from neurolens.layer1_ingest import file_check as fc  # noqa: E402
from neurolens.layer3_features.procedures import classify, intervals, tag_markers  # noqa: E402

FILE = ROOT / "docs/technician_memo_ru.docx"


def words():
    d = docx.Document(FILE)
    return "\n".join([p.text for p in d.paragraphs] + [c.text for t in d.tables for r in t.rows for c in r.cells])


def test_every_marker_is_recognised_with_its_meaning():
    assert {k for k, _, _ in memo.MARKS} == {"eyes_closed", "eyes_open", "hv_start", "hv_end", "photic"}
    for kind, text, _ in memo.MARKS:
        got = classify(text)
        assert got and got[0] == kind, (text, got)
        assert text in words()
    assert classify("ФС 6 Гц") == ("photic", 6.0)
    for text in memo.FREE:
        assert classify(text) is None, text                         # these are for the physician and must not be taken for a test


def test_a_recording_marked_by_the_memo_gives_the_right_intervals():
    m = [Marker(onset_s=t, text=x) for t, x in ((60, "глаза закрыты"), (300, "глаза открыты"), (320, "глаза закрыты"), (600, "ГВ"), (780, "ГВ конец"), (900, "ФС 6 Гц"), (910, "ФС 10 Гц"))]
    iv = intervals(tag_markers(m)[0], 1200)
    assert iv["hv"] == [(600, 780)] and [x[2] for x in iv["photic"]] == [6.0, 10.0] and len(iv["eyes_closed"]) == 2 and len(iv["eyes_open"]) == 1


def test_numbers_are_those_the_program_checks():
    t = words()
    assert f"не меньше {fc.RECOMMENDED_DURATION_MIN:g} минут" in t and f"{fc.RECOMMENDED_FS_HZ:g} Гц" in t and f"{fc.RECOMMENDED_1020} электродов" in t


def test_it_decides_nothing_for_the_physician():
    t = words().lower()
    assert "решает врач" in t and "зовите врача" in t and "порядок вашего отделения" in t
    assert not any(w in t for w in ("диазепам", "вколо", "доза", "противосудорож"))


@pytest.mark.skipif(not shutil.which("soffice") or not shutil.which("pdfinfo"), reason="needs LibreOffice")
def test_it_is_one_page(tmp_path):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(tmp_path), str(FILE)], capture_output=True, timeout=100, check=True)
    out = subprocess.run(["pdfinfo", str(tmp_path / "technician_memo_ru.pdf")], capture_output=True, text=True).stdout
    assert "Pages:           1" in out


def test_it_travels_with_the_clinic_folder():
    assert "technician_memo_ru.docx" in (ROOT / "scripts/build_windows_bundle.py").read_text(encoding="utf-8")
