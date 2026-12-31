"""Increment 202: third sheet for the physicians, nerve conduction and needle EMG. The page's answers were fixed before any physician answered."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
docx = pytest.importorskip("docx")
import nerve_doctor_sheet3 as sheet  # noqa: E402
import nerve_enmg as enmg  # noqa: E402
from test_nerve_enmg import many  # noqa: E402


@pytest.fixture(scope="module")
def text():
    d = docx.Document(ROOT / "docs/nerve_doctor_sheet3_ru.docx")
    body = []
    for el in d.element.body:
        body.append("".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")))
    return body, [[c.text for c in r.cells] for t in d.tables for r in t.rows]


def test_the_page_answers_as_written_in_the_report():
    assert len(sheet.CASES) >= 18
    for c, r in zip(sheet.CASES, many(*[{"v": c["v"]} for c in sheet.CASES])):
        assert r["ids"] == c["is"] and bool(r["urgent"]) == bool(c.get("urgent")), (c["story"], r["ids"])
    said = (ROOT / "docs/increment202_report.md").read_text(encoding="utf-8")
    for i, c in enumerate(sheet.CASES, 1):
        assert f"Случай {i} — {c['answer']}" in said


def test_nothing_abnormal_is_hidden_from_the_physician():
    for c, r in zip(sheet.CASES, many(*[{"v": c["v"]} for c in sheet.CASES])):
        shown = sheet.shown(c)
        odd = {k for k, x in c["v"].items() if enmg.HEALTHY.get(k) != x}
        assert odd <= shown, (c["story"], odd - shown)


def test_answers_are_not_given_away(text):
    body, _ = text
    cut = next(i for i, x in enumerate(body) if x.startswith("Часть 3"))
    before = " ".join(body[:cut])
    for k, (name, why) in enmg.TEXT.items():
        assert why not in before and (k in ("root", "nerve", "muscle") or name not in before), name
    assert not any(c["answer"] in before for c in sheet.CASES) and "вне нормы" not in before


def test_every_rule_text_and_norm_is_there(text):
    body, rows = text
    flat = " ".join(c for r in rows for c in r)
    assert all(c["rule"] in flat for c in enmg.CRITERIA) and all(a in flat and b in flat for a, b in enmg.TEXT.values())
    assert len([r for r in rows if re.fullmatch(r"К\d+", r[0])]) == len(sheet.CURVES)
    assert len([r for r in rows if re.fullmatch(r"Н\d+", r[0])]) == len(enmg.NORMS["preston"]["lim"])


def test_the_sheet_fits_the_page():
    page = (ROOT / "docs/nerve_path.html").read_text(encoding="utf-8")
    data = json.JSONDecoder().raw_decode(page, page.index("{", page.index("D=")))[0]["enmg"]
    assert data["text"] == json.loads(json.dumps(enmg.TEXT)) and data["criteria"] == json.loads(json.dumps(enmg.CRITERIA))
