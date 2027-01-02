"""Increment 241: sixth sheet, the section on events. Our answers are written down before any physician answers."""
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
docx = pytest.importorskip("docx")
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
import nerve_doctor_sheet6 as sheet  # noqa: E402
import nerve_event as ev  # noqa: E402
from compare_doctor_sheets import items  # noqa: E402

SAID = (ROOT / "docs/increment241_report.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def body():
    d = docx.Document(ROOT / "docs/nerve_doctor_sheet6_ru.docx")
    return ["".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")) for el in d.element.body]


def test_answers_are_written_down_before_the_physician():
    for line in sheet.answers():
        assert line in SAID, line


def test_answers_are_not_given_away(body):
    cut = next(i for i, x in enumerate(body) if x.startswith("Часть 3"))
    before = " ".join(body[:cut])
    assert not any(n in before for n in ev.EVENTS.values()) and not any(c["why"] in before for c in sheet.people())
    assert all(c["story"] in before for c in sheet.people()) and len(sheet.people()) == 14
    assert sum(c["ambulance_now"] for c in sheet.people()) in range(5, 10), "neither answer may be the usual one"


def test_every_warning_and_text_of_the_page_is_on_the_sheet(body):
    flat = " ".join(body)
    w = sheet.warnings()
    assert len(w) > 20 and any("одной стороны" in x for x in w) and any("сахар" in x for x in w)
    js = (ROOT / "scripts/nerve_event.js").read_text(encoding="utf-8")
    for text in re.findall(r"(?:call|today\.push)\('([^']+)'\)", js):
        assert text in w, text
    assert all(x in flat for x in w) and all(t in flat for t in [*ev.TELL.values(), *ev.TESTS.values()]) and all(x in flat for s in ev.STUDIES for x in s)


def test_the_comparison_knows_the_sheet():
    it = items(6)
    codes = [x["код"] for x in it]
    assert len(set(codes)) == len(codes) == 14 + len(sheet.PICTURES) + len(sheet.warnings()) + 11
    assert [x["срочно у нас"] for x in it[:14]] == [bool(r["ambulance"]) for r in sheet.page(sheet.people())]


def test_the_letter_and_the_sheet_belong_together():
    letter = (ROOT / "docs/letter_neurologist_sheet6_ru.md").read_text(encoding="utf-8")
    assert "nerve_doctor_sheet6_ru.docx" in letter and not re.search("increment|отчёт", letter)
