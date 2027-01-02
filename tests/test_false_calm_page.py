"""Increment 234: the words on the screen (docs/increment234_protocol.md). The whole hunt needs a browser and is run by hand or where one is installed."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hunt_false_calm_page as h  # noqa: E402

BROWSER = bool(shutil.which("node")) and subprocess.run(["node", "-e", "require('fs').accessSync(require('playwright').chromium.executablePath())"], capture_output=True).returncode == 0


@pytest.mark.skipif(not BROWSER, reason="a browser for node is needed")
def test_no_bad_value_reads_as_calm_on_the_screen():
    a = list(h.asks())
    assert len(a) > 4000
    a = a[::7]
    bad = h.read(ROOT / "docs/nerve_path.html", a)
    assert not bad, (len(bad), [(a[i][1:3], w, t) for i, w, t in bad[:6]])


@pytest.mark.skipif(not BROWSER, reason="a browser for node is needed")
def test_the_hunt_sees_false_calm_when_it_is_there(tmp_path):
    """The page with the words of the warning taken out must be caught."""
    page = (ROOT / "docs/nerve_path.html").read_text(encoding="utf-8")
    cut = page.replace("!r.red&&r.open.length?", "false?")
    assert cut != page
    (tmp_path / "p.html").write_text(cut, encoding="utf-8")
    assert h.read(tmp_path / "p.html", [("enmg", "", "", {"enmg": {"median.dml|R": 5.4}})])


def test_the_words_are_in_place():
    ui = (ROOT / "scripts/nerve_exam_ui.js").read_text(encoding="utf-8")
    assert "Место пока не названо" in ui
    line = (ROOT / "scripts/nerve_line_ui.js").read_text(encoding="utf-8")
    assert "Отклонения есть на другой линии" in line and json.dumps(list(h.asks())[0][3])
