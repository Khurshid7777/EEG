"""Increment 215: the physicians' answers against ours. The order of the work is fixed before the first answer came."""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("docx")
import compare_doctor_sheets as cmp  # noqa: E402


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_every_question_of_the_sheet_has_a_row(n):
    import docx

    rows = cmp.items(n)
    codes = [r["код"] for r in rows]
    assert len(codes) == len(set(codes)) and all(r["вопрос"] and r["наш ответ"] for r in rows)
    d = docx.Document(ROOT / f"docs/{cmp.FILES[n]}")
    printed = {c.text.strip() for t in d.tables for r in t.rows for c in r.cells[:1]} | {p.text.split(".")[0].strip() for p in d.paragraphs}
    missing = [c for c in codes if c not in printed]
    assert not missing, missing
    import re

    asked = {x for x in printed if re.fullmatch(r"[А-ЯЭ]\d+", x)}
    assert asked <= set(codes) | {x for x in asked if n == 3 and x.startswith("Н")}, asked - set(codes)


def fill(tmp_path, n, **answers):
    p = tmp_path / "a.csv"
    cmp.blank(n, p)
    rows = list(csv.DictReader(p.open(encoding="utf-8-sig"), delimiter=";"))
    for r in rows:
        r.update(answers.get(r["код"], {}))
    cmp.write(rows, p)
    return p


def test_the_blank_does_not_show_our_answer_while_the_words_are_copied(tmp_path):
    p = tmp_path / "b.csv"
    cmp.blank(4, p)
    t = p.read_text(encoding="utf-8-sig")
    assert "наш ответ" not in t and "слуховой нерв или нижняя часть моста" not in t


def test_danger_first(tmp_path):
    p = fill(tmp_path, 4, А1={"ответ врача": "нет", "совпало": "нет", "срочно": "нет"}, А6={"ответ врача": "да", "совпало": "нет", "срочно": "да"}, С3={"ответ врача": "+", "совпало": "да"}, С5={"ответ врача": "не так", "совпало": "нет"},
             П1={"ответ врача": "?", "совпало": "?"})
    r = cmp.compare(4, p)
    assert [x["код"] for x in r["missed"]] == ["А6"] and [x["код"] for x in r["extra"]] == ["А1"] and [x["код"] for x in r["wrong"]] == ["С5"] and [x["код"] for x in r["unsure"]] == ["П1"]
    assert r["answered"] == 5 and r["agree"] == 1
    t = cmp.report(4, p)
    assert t.index("А6") < t.index("С5") < t.index("А1") and "Один врач" in t


def test_a_verdict_needs_the_physicians_words_first(tmp_path):
    with pytest.raises(SystemExit, match="А2"):
        cmp.compare(4, fill(tmp_path, 4, А2={"совпало": "да"}))
    with pytest.raises(SystemExit, match="А2"):
        cmp.compare(4, fill(tmp_path, 4, А2={"ответ врача": "да", "совпало": "наверное"}))


def test_nothing_is_written_into_the_repository():
    with pytest.raises(SystemExit):
        cmp.blank(1, ROOT / "docs/answers.csv")
