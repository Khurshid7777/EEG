"""The sheet shows a neurologist what the page really does, and does not give away its answers to the cases."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_doctor_sheet as sheet  # noqa: E402


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
def test_the_page_does_what_the_sheet_says():
    from assess_nerve_cases import assess

    rows = [{"id": i, "marks": sheet.marks(m), "place": p, "also": [], "urgent": False} for i, (_, _, m, p) in enumerate(sheet.RULES, 1)]
    assert [x["id"] for x in assess(rows) if not x["first"]] == []
    alarms = [{"id": i, "marks": sheet.marks(m), "place": "", "also": [], "urgent": True} for i, (_, m) in enumerate(sheet.URGENT, 1)]
    assert [x["id"] for x in assess(alarms) if not x["warned"]] == []


def test_the_answers_are_not_given_away(tmp_path):
    from docx import Document

    sheet.build(tmp_path / "a.docx")
    d = Document(str(tmp_path / "a.docx"))
    text = " ".join([p.text for p in d.paragraphs] + [c.text for t in d.tables for r in t.rows for c in r.cells])
    cases = {c["id"]: c for c in json.loads((ROOT / "scripts/nerve_cases.json").read_text(encoding="utf-8"))}
    for k in sheet.CASES:
        assert cases[k]["story"] in text and cases[k]["disease"] not in text and cases[k]["why"] not in text
    assert [c.text for c in d.tables[0].rows[1].cells][2:] == ["", "", ""]
