"""Seventh sheet, for a child neurologist or a paediatrician (about 50 minutes): what was it, what cannot wait (increment 243).

    python scripts/nerve_doctor_sheet7.py docs/nerve_doctor_sheet7_ru.docx
Questions first, without our answers; then the texts of the page."""
from __future__ import annotations

import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path

import nerve_event_kid as kid
from nerve_doctor_sheet6 import HERE, finish, node, picture, start

PEOPLE = [(3, 24), (3, 2), (2, 2), (3, 5), (1, 26), (3, 20), (3, 31), (2, 28), (3, 8), (2, 38), (3, 13), (3, 34), (3, 18), (3, 37)]      # (blind set, number)
PICTURES = ["breath", "absence", "jitter", "spasm"]
QUESTIONS = [
    "До какого возраста любой жар требует скорой: до 1, 3 или 6 месяцев? У нас до 6.",
    "Судороги при жаре уже бывали, врач знает, приступ короткий, ребёнок играет. Достаточно показать врачу сегодня?",
    "Малыш впервые посинел при плаче и сразу пришёл в себя. Скорая или осмотр в ближайшие дни?",
    "Что написать о первой помощи при судорогах у ребёнка? Предлагаем: «На бок, засечь время, не держать, ничего в рот».",
    "Можно ли странице называть возможное событие, если срочное она показывает первым?",
    "Какого опасного состояния не хватает?",
    "Какой вопрос родителям вы задаёте всегда, а у нас его нет?",
]


def people() -> list[dict]:
    sets = {n: {c["id"]: c for c in json.loads((HERE / f"nerve_event_kid_cases{n}.json").read_text(encoding="utf-8"))} for n in (1, 2, 3)}
    return [sets[n][i] for n, i in PEOPLE]


def page(cases: list[dict]) -> list[dict]:
    return node("d.map(v=>E.kidRead(v))", [c["answers"] for c in cases])


@lru_cache
def warnings() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Every warning the page can give (at once, later), found by asking it."""
    keys = [(k, [a] if m else a) for k, _, m, l in kid.QUESTIONS for a, _ in l]
    asks = [dict(c) for n in (1, 2, 3) for c in itertools.combinations(keys, n) if len({k for k, _ in c}) == n]
    done = {"now": "well", "times": "before", "aware": "no", "after": "clear", "dur": "sec"}
    asks += [{**done, "age": a, "before": [b], "move": "limp"} for a in ("tod", "teen") for b in ("cry", "stand")] + [{**done, "age": "kid", "body": ["epi"], "move": "stiff"}, {**done, "age": "tod", "body": ["fever", "febrile"], "move": "stiff"}]
    now, soon = node("(()=>{const r=d.map(v=>E.kidRead(v));return ['red','soon'].map(k=>[...new Set(r.flatMap(x=>x[k]))].sort())})()", asks)
    return tuple(now), tuple(soon)


def answers() -> list[str]:
    """What is written into the report before the sheet is sent."""
    say = lambda x: "срочно" if x else "не срочно"  # noqa: E731
    out = [f"С{i} — автор: {kid.EVENTS[c['event']].lower()}, {say(c['urgent'])}; страница: {say(r['red'])}" for i, (c, r) in enumerate(zip(people(), page(people())), 1)]
    return out + [f"Р{i} — {kid.EVENTS[k].lower()}" for i, k in enumerate(PICTURES, 1)]


def build(out: Path) -> None:
    d, table = start()
    d.add_heading("Лист 7. Дети: судороги, замирания, обмороки, дрожь", 1)
    d.add_paragraph("Для детского невролога или педиатра. Это раздел учебной страницы, в лечении она не используется. Дети придуманы, тексты и рисунки составила программа, врач их ещё не видел.")
    p = d.add_paragraph()
    p.add_run("Нужно около 50 минут, можно в два приёма. ").bold = True
    p.add_run("Части 1 и 2 заполните первыми, не открывая страницу и не читая дальше: мы сравним ваши ответы с её ответами. Если времени мало, хватит частей 1 и 3.")
    d.add_heading("Часть 1. Что это было и насколько срочно?", 2)
    d.add_paragraph("Ответьте как по телефону: переспросить нельзя. Срочность: С — скорая, Б — больница сегодня же, В — к врачу в обычном порядке.")
    table(["№", "Рассказ", "Что это, о чём думаете?", "С / Б / В", "Что проверить первым?"], [[f"С{i}", c["story"], "", "", ""] for i, c in enumerate(people(), 1)], [1.3, 12.6, 6.2, 2.0, 4.9], tall=1.7)
    d.add_page_break()
    d.add_heading("Часть 2. Что за событие на рисунке?", 2)
    d.add_paragraph("Пять записей одного момента, ноль на шкале — начало события. Нарисовано по формулам, ритмы замедлены, считать пульс по рисунку нельзя.")
    table(["№", "Рисунок", "Что это?", "Что нарисовано неправдоподобно?"], [[f"Р{i}", [picture(kid.DRAW[k])], "", ""] for i, k in enumerate(PICTURES, 1)], [1.3, 11.6, 6.5, 7.6])
    d.add_page_break()
    d.add_heading("Часть 3. Что пишет страница о срочности", 2)
    d.add_paragraph("Важнее всего: чего не хватает, что лишнее, где срок неверный. Если верно, поставьте «+».")
    now, soon = warnings()
    table(["№", "Сразу", "Верно? (+ / ? / как надо)"], [[f"Н{i}", x, ""] for i, x in enumerate(now, 1)], [1.3, 16.7, 9.0], 10)
    d.add_paragraph()
    table(["№", "Можно подождать до врача", "Верно? (+ / ? / как надо)"], [[f"В{i}", x, ""] for i, x in enumerate(soon, 1)], [1.3, 16.7, 9.0], 10)
    d.add_page_break()
    d.add_heading("Часть 4. Двенадцать событий", 2)
    rows = []
    for i, (k, name) in enumerate(kid.EVENTS.items(), 1):
        pro, con = kid.SIGNS[k]
        text = ["**Что происходит: ", kid.TELL[k] + "\n", "**Обычно за: ", "; ".join(pro) + ".\n"] + (["**Обычно против: ", "; ".join(con) + ".\n"] if con else []) + ["**Чем проверить: ", kid.TESTS[k]]
        rows.append([f"К{i}", ["**" + name, f"\n{kid.URGENT[k]}" if k in kid.URGENT else ""], text, ""])
    table(["№", "Событие", "Текст страницы", "Верно? (+ / ? / как надо)"], rows, [1.3, 4.2, 14.0, 7.5], 10)
    d.add_paragraph()
    finish(d, QUESTIONS, out)


if __name__ == "__main__":
    if sys.argv[1] == "answers":
        print("\n".join("- " + x for x in answers()))
    else:
        build(Path(sys.argv[1]))
