"""Increment 231: fifth sheet. The page's answers were written down before any physician answered."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
docx = pytest.importorskip("docx")
import nerve_doctor_sheet5 as sheet  # noqa: E402
import nerve_line as line  # noqa: E402
from compare_doctor_sheets import items  # noqa: E402
from nerve_syndromes import SYNDROMES  # noqa: E402

SAID = (ROOT / "docs/increment231_report.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def body():
    d = docx.Document(ROOT / "docs/nerve_doctor_sheet5_ru.docx")
    return ["".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")) for el in d.element.body]


def test_answers_are_written_down_before_the_physician():
    for i, (k, _) in enumerate(sheet.DRAWINGS, 1):
        assert f"Р{i} — {sheet.BY[k]['name']}{', срочно' if sheet.BY[k]['urgent'] else ''}" in SAID, i


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
def test_places_are_written_down_with_the_mistake_of_the_page():
    from assess_nerve_line import read

    for i, (c, r) in enumerate(zip(sheet.people(), read(sheet.people())), 1):
        assert f"У{i} — автор: {line.STATIONS[c['station']].lower()}, страница: {', '.join(line.STATIONS[k].lower() for k in r['meet'])}" in SAID, i


def test_answers_are_not_given_away(body):
    before = " ".join(body[:next(i for i, x in enumerate(body) if x.startswith("Часть 3"))])
    assert not any(s["name"] in before for s in SYNDROMES) and not any(c["why"] in before for c in sheet.people())
    js = (ROOT / "scripts/nerve_doctor_pictures5.js").read_text(encoding="utf-8")
    assert all(w in js for w in ("Больной глаз", "'#b3261e','#35506b'"))
    for word in ("Нехватка B12", "Инфаркт", "больная"):          # a drawing whose words tell the answer is not asked about
        assert word not in js
    assert not {k for k, _ in sheet.DRAWINGS} & {"b12", "mep", "syr", "sma", "icu"}


def test_every_text_of_the_page_is_on_the_sheet(body):
    flat = " ".join(body)
    for s in SYNDROMES:
        assert all(s[k] in flat for k in ("name", "alert", "typical", "proof", "eeg", "enmg", "twin")), s["name"]
    assert all(x in flat for x in line.PAIRS.values()) and all(x["text"] in flat for x in line.TIME.values())


def test_every_result_of_a_person_is_told(body):
    flat = " ".join(body)
    for c in sheet.people():
        f = sheet.facts(c)
        assert all(x in flat for x in f)
        t = " ".join(f)
        for k, x in c["enmg"].items():
            assert not isinstance(x, (int, float)) or str(x).replace(".", ",") in t, (c["id"], k)
        assert t.count("Игла") == any(k.startswith("needle.") for k in c["enmg"]) and t.count("Магнитная") == len(c["line"])


def test_the_comparison_knows_the_sheet():
    it = items(5)
    codes = [x["код"] for x in it]
    assert codes[:2] == ["Р1", "Р2"] and len(set(codes)) == len(codes) == 12 + 6 + 24 + len(line.PAIRS) + len(line.TIME)
    assert sum(bool(x["срочно у нас"]) for x in it if x["код"].startswith("Б")) == sum(s["urgent"] for s in SYNDROMES)


def test_the_letter_and_the_sheet_belong_together():
    letter = (ROOT / "docs/letter_neurologist_sheet5_ru.md").read_text(encoding="utf-8")
    assert "nerve_doctor_sheet5_ru.docx" in letter and "24 болезни" in letter and not re.search("increment|отчёт", letter)
    assert len(SYNDROMES) == 24 and len(json.dumps(sheet.PATHS)) > 0
