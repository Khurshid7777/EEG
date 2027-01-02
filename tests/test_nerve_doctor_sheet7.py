"""Increment 243: seventh sheet, children. Our answers are written down before any physician answers."""
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
docx = pytest.importorskip("docx")
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
import nerve_doctor_sheet7 as sheet  # noqa: E402
import nerve_event_kid as kid  # noqa: E402
from compare_doctor_sheets import items  # noqa: E402

SAID = (ROOT / "docs/increment243_report.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def body():
    d = docx.Document(ROOT / "docs/nerve_doctor_sheet7_ru.docx")
    return ["".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")) for el in d.element.body]


def test_answers_are_written_down_before_the_physician():
    for line in sheet.answers():
        assert line in SAID, line


def test_answers_are_not_given_away(body):
    before = " ".join(body[:next(i for i, x in enumerate(body) if x.startswith("Часть 3"))])
    assert not any(n in before for n in kid.EVENTS.values()) and not any(c["why"] in before for c in sheet.people())
    assert all(c["story"] in before for c in sheet.people()) and len(sheet.people()) == 14
    assert sum(c["urgent"] for c in sheet.people()) in range(5, 10)


def test_every_warning_and_text_is_on_the_sheet(body):
    flat = " ".join(body)
    now, soon = sheet.warnings()
    js = (ROOT / "scripts/nerve_event.js").read_text(encoding="utf-8")
    js = js[js.index("function kidRead"):js.index("// four recordings")]
    said = {t for t in re.findall(r"'([^']{25,})'", js) if re.match("[А-ЯЁ]", t)}
    assert len(said) > 35 and said <= {*now, *soon}, said - {*now, *soon}
    assert all(x in flat for x in (*now, *soon)) and all(t in flat for t in [*kid.TELL.values(), *kid.TESTS.values()])
    assert all(x in flat for a, b in kid.SIGNS.values() for x in [*a, *b])


def test_the_comparison_knows_the_sheet():
    it = items(7)
    codes = [x["код"] for x in it]
    assert len(set(codes)) == len(codes) == 14 + len(sheet.PICTURES) + sum(map(len, sheet.warnings())) + 12
    assert [x["срочно у нас"] for x in it[:14]] == [bool(r["red"]) for r in sheet.page(sheet.people())]


def test_the_letter_and_the_sheet_belong_together():
    letter = (ROOT / "docs/letter_child_neurologist_sheet7_ru.md").read_text(encoding="utf-8")
    assert "nerve_doctor_sheet7_ru.docx" in letter and not re.search("increment|отчёт", letter)
