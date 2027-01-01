"""Increment 213: fourth sheet. The page's answers were written down before any physician answered."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
docx = pytest.importorskip("docx")
import nerve_doctor_sheet4 as sheet  # noqa: E402
import nerve_auto as auto  # noqa: E402
import nerve_ear as ear  # noqa: E402
import nerve_enmg as enmg  # noqa: E402
import nerve_whole as whole  # noqa: E402
from assess_urgent_alarms import warnings  # noqa: E402
from test_nerve_auto import many as pulse_many  # noqa: E402
from test_nerve_ear import many  # noqa: E402

SAID = lambda: (ROOT / "docs/increment213_report.md").read_text(encoding="utf-8")  # noqa: E731


@pytest.fixture(scope="module")
def text():
    d = docx.Document(ROOT / "docs/nerve_doctor_sheet4_ru.docx")
    return ["".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")) for el in d.element.body], [[c.text for c in r.cells] for t in d.tables for r in t.rows]


def test_hearing_answers_are_written_down():
    for i, (c, r) in enumerate(zip(sheet.EARS, many(*[c["v"] for c in sheet.EARS])), 1):
        assert r["ids"] == c["is"] and bool(r["urgent"]) == bool(c.get("urgent")), (c["story"], r["ids"])
        assert f"Запись {i} — {c['answer']}" in SAID()


def test_pulse_answers_are_written_down(text):
    flat = " ".join(text[0])
    for i, (c, r) in enumerate(zip(sheet.PULSE, pulse_many(*[c["v"] for c in sheet.PULSE])), 1):
        assert r["ids"] == c["is"] and not r["urgent"] and f"Проба {i} — {c['answer']}" in SAID(), c["story"]
        t = " ".join(sheet.pulse(c["v"]))
        assert all(x in flat for x in sheet.pulse(c["v"])) and all(sheet.ru(x) in t for k, x in c["v"].items() if not isinstance(x, str))


def test_urgency_answers_are_written_down():
    c = sheet.stories()
    for i, (x, w) in enumerate(zip(c, warnings([x["marks"] for x in c])), 1):
        assert f"А{i} — автор: {'да' if x['urgent'] else 'нет'}, страница: {'да' if w else 'нет'}" in SAID(), i


def test_people_answers_are_written_down():
    for i, k in enumerate(sheet.WHOLE, 1):
        p = whole.people()[k]
        assert f"Человек {i} — {p['main'] or 'места нет'}{', срочно' if p.get('urgent') else ''}" in SAID(), k


def test_nothing_abnormal_is_hidden(text):
    flat = " ".join(text[0])
    for k in sheet.WHOLE:
        p = whole.people()[k]
        t = " ".join(sheet.results(p))
        assert t.count(": ") and all(x in flat for x in sheet.results(p))
        odd = [x for n, x in p.get("enmg", {}).items() if "|" in n and n.split(".")[0] in enmg.NERVES and enmg.HEALTHY.get(n) != x]
        assert all(sheet.ru(x) in t for x in odd)
        other = {n for n, x in p.get("enmg", {}).items() if enmg.HEALTHY.get(n) != x and n.split(".")[0] not in enmg.NERVES and p["marks"].get(f"{n}|M") != "bad"}
        assert not other, (k, other)


def test_answers_are_not_given_away(text):
    body, rows = text
    before = " ".join(body[:next(i for i, x in enumerate(body) if x.startswith("Часть 5"))])
    assert not any(c["answer"] in before for c in [*sheet.EARS, *sheet.PULSE]) and not any(w in before for _, w in [*ear.TEXT.values(), *auto.TEXT.values()])
    assert not any(p["name"] in before for p in whole.people().values()) and not any(c["disease"] in before for c in sheet.stories())
    assert not re.search(r"моргани|разряд отмет|приступ отмет", before, re.I)


def test_every_rule_and_text_is_there(text):
    flat = " ".join(c for r in text[1] for c in r)
    assert all(c["rule"] in flat for c in [*ear.CRITERIA, *auto.CRITERIA]) and all(b in flat for _, b in auto.TEXT.values()) and all(a in flat and b in flat for a, b in ear.TEXT.values()) and all(a in flat for a, _ in sheet.WARNINGS)
