"""Sixth sheet for a neurologist (about an hour, two sittings): what was it, what cannot wait (increment 241).

    python scripts/nerve_doctor_sheet6.py docs/nerve_doctor_sheet6_ru.docx
Questions first, without our answers; then the texts of the page."""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import nerve_event as ev

HERE = Path(__file__).resolve().parent
PEOPLE = [(1, 18), (1, 6), (2, 19), (1, 24), (1, 33), (1, 38), (2, 14), (1, 15), (1, 3), (1, 26), (1, 30), (2, 4), (2, 33), (2, 37)]      # (blind set, number)
PICTURES = ["faint", "func", "big", "jerks"]
QUESTIONS = [
    "Можно ли странице называть возможные события, если срочное она показывает первым? Да / нет / при условии:",
    "Нужна ли на странице первая помощь? Предлагаем: «На бок, засечь время, не держать, ничего в рот». Верно ли, что добавить?",
    "Нужна ли строка: «До врача не водить, не купаться одному, не работать на высоте»? Для каких событий?",
    "Если возможен низкий сахар, писать ли: «Если глотает, дайте сладкое»?",
    "Когда ребёнку после судорог или потери сознания скорая не нужна? (детская часть страницы готовится отдельно)",
    "Какого частого или опасного события не хватает?",
    "Какой вопрос очевидцу вы задаёте всегда, а у нас его нет?",
]


def node(code: str, data) -> list:
    p = subprocess.run(["node", "-e", f"const E=require(process.argv[1]+'/nerve_event.js'),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify({code}))", str(HERE)], input=json.dumps(data), capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(p.stderr[-600:])
    return json.loads(p.stdout)


def people() -> list[dict]:
    sets = {n: {c["id"]: c for c in json.loads((HERE / f"nerve_event_cases{n}.json").read_text(encoding="utf-8"))} for n in (1, 2)}
    return [sets[n][i] for n, i in PEOPLE]


def page(cases: list[dict]) -> list[dict]:
    return node("d[1].map(v=>E.eventRead(d[0],v))", [ev.data(), [{"age": c["age"], **c["answers"]} for c in cases]])


@lru_cache
def warnings() -> tuple[str, ...]:
    """Every warning the page can give, found by asking it, so that none is left out of the sheet."""
    keys = [(k, [a] if m else a) for k, _, m, l in ev.QUESTIONS for a, _ in l]
    asks = [dict(c) | {"age": age} for age in (40, 70, 5) for n in (1, 2) for c in itertools.combinations(keys, n) if len({k for k, _ in c}) == n]
    asks += [{"age": 70, "aware": "yes", "before": ["rose"], "move": "beat", "where": "one", "dur": "min"}, {"age": 70, "aware": "yes", "move": "beat", "where": "one", "dur": "min"},
             {"age": 50, "now": "often", "times": "first", "aware": "yes", "move": "rhythm", "where": "hands", "dur": "always", "when": "hold"}]
    asks += [{"age": 40, "times": "first", "where": "one", "move": "rhythm"}]
    asks += [{"age": 40, "aware": "no", "before": [b], "move": m} for b in ("nothing", "sleep") for m in ("limp", "twitch")]
    now, today = node("['ambulance','today'].map(k=>[...new Set(d[1].flatMap(v=>E.eventRead(d[0],v)[k]))].sort())", [ev.data(), asks])
    return tuple([*now, *today])


def answers() -> list[str]:
    """What is written into the report before the sheet is sent."""
    out = []
    for i, (c, r) in enumerate(zip(people(), page(people())), 1):
        out.append(f"С{i} — автор: {ev.EVENTS[c['event']].lower()}, скорая {'да' if c['ambulance_now'] else 'нет'}; страница: {', '.join(x['name'].lower() for x in r['list']) or 'не называет'}, скорая {'да' if r['ambulance'] else 'нет'}")
    return out + [f"Р{i} — {ev.EVENTS[k].lower()}" for i, k in enumerate(PICTURES, 1)]


def picture(kind: str) -> BytesIO:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = node("E.eventTracks(d)", kind)
    rows = [("aware", "Отвечает", (-.15, 1.2)), ("eeg", "ЭЭГ", (-1.3, 1.3)), ("bp", "Давление", (0, 1.5)), ("ecg", "ЭКГ", (-.2, 1.2)), ("emg", "ЭМГ", (-3, 3))]
    fig, ax = plt.subplots(5, 1, figsize=(6.4, 4.3), sharex=True, gridspec_kw={"hspace": .1, "left": .14, "right": .99, "top": .99, "bottom": .09})
    for x, (k, name, lim) in zip(ax, rows):
        x.plot(t["t"], t[k], color="#1f2937", lw=1.4 if k in ("aware", "bp") else .6)
        x.set_ylim(*lim)
        x.set_xlim(-10, 50)
        x.set_yticks([])
        x.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=10)
        for s in x.spines.values():
            s.set_color("#d1d5db")
    ax[-1].set_xticks([0, 20, 40], ["0", "20", "40 секунд"])
    out = BytesIO()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    out.seek(0)
    return out


def start():
    """An empty landscape sheet and the table of it (used by sheet 7 too)."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    d = Document()
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(10.5)
    d.styles["Normal"].paragraph_format.space_after = Pt(4)
    sec = d.sections[0]
    sec.orientation, sec.page_width, sec.page_height = WD_ORIENT.LANDSCAPE, Cm(29.7), Cm(21)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(1.3)

    def table(head, rows, widths, size=10.5, tall=0.0):
        t = d.add_table(rows=1, cols=len(head), style="Table Grid")
        t.autofit = False
        for c, w in zip(t.columns, widths):
            c.width = Cm(w)
        for r, cells in enumerate([head, *rows]):
            row = t.rows[0] if r == 0 else t.add_row()
            if r and tall:
                row.height = Cm(tall)
            flag = OxmlElement("w:cantSplit" if r else "w:tblHeader")
            flag.set(qn("w:val"), "true")
            row._tr.get_or_add_trPr().append(flag)
            for c, x, w in zip(row.cells, cells, widths):
                c.width = Cm(w)
                q = c.paragraphs[0]
                q.paragraph_format.space_after = Pt(0)
                for part in x if isinstance(x, list) else [x]:
                    run = q.add_run()
                    if isinstance(part, BytesIO):
                        run.add_picture(part, width=Cm(11))
                    else:
                        run.text, run.bold, run.font.size = str(part).removeprefix("**"), r == 0 or str(part).startswith("**"), Pt(size)

    return d, table


def finish(d, questions: list[str], out: Path) -> None:
    d.add_heading("Последние вопросы", 2)
    for q in questions:
        x = d.add_paragraph(q, style="List Number")
        x.paragraph_format.keep_with_next = True
        d.add_paragraph("_" * 100)
    d.add_paragraph("Спасибо! Можно сфотографировать заполненный лист и прислать фото.")
    d.save(out)


def build(out: Path) -> None:
    d, table = start()
    d.add_heading("Лист 6. Что это было: приступ, обморок, дрожь", 1)
    d.add_paragraph("Для невролога. Это раздел учебной страницы, в лечении она не используется. Люди придуманы, тексты и рисунки составила программа, врач их ещё не видел.")
    p = d.add_paragraph()
    p.add_run("Нужно около часа, удобно в два приёма. ").bold = True
    p.add_run("Части 1 и 2 заполните первыми, не открывая страницу и не читая дальше: мы сравним ваши ответы с её ответами. Если времени мало, хватит частей 1 и 3.")
    d.add_heading("Часть 1. Что это было и нужна ли скорая сейчас?", 2)
    d.add_paragraph("Ответьте как по телефону: рассказ короткий, переспросить нельзя. Если вариантов несколько, впишите их по порядку. Скорая: «да», если вызывать сейчас; «нет», если можно к врачу в обычном порядке.")
    table(["№", "Рассказ", "Что это, о чём думаете?", "Скорая сейчас?", "Какое исследование первым?"], [[f"С{i}", f"{c['age']} {'год' if c['age'] % 10 == 1 and c['age'] != 11 else 'года' if c['age'] % 10 in (2, 3, 4) and c['age'] not in (12, 13, 14) else 'лет'}. {c['story']}", "", "", ""] for i, c in enumerate(people(), 1)], [1.3, 12.2, 6.2, 2.6, 4.7], tall=1.7)
    d.add_page_break()
    d.add_heading("Часть 2. Что за событие на рисунке?", 2)
    d.add_paragraph("Пять записей одного момента, ноль на шкале — начало события. Нарисовано по формулам, ритмы замедлены, считать пульс по рисунку нельзя.")
    table(["№", "Рисунок", "Что это?", "Что нарисовано неправдоподобно?"], [[f"Р{i}", [picture(k)], "", ""] for i, k in enumerate(PICTURES, 1)], [1.3, 11.6, 6.5, 7.6])
    d.add_page_break()
    d.add_heading("Часть 3. Что не может ждать", 2)
    d.add_paragraph("Это все предупреждения страницы. Важнее всего: чего не хватает, что лишнее, где скорая не нужна. Если верно, поставьте «+».")
    table(["№", "Страница пишет", "Верно? (+ / ? / как надо)"], [[f"Н{i}", x, ""] for i, x in enumerate(warnings(), 1)], [1.3, 16.7, 9.0])
    d.add_page_break()
    d.add_heading("Часть 4. Одиннадцать событий", 2)
    t = {f"{k}.{a}": x for k, _, _, l in ev.QUESTIONS for a, x in l}
    rows = []
    for i, (k, name) in enumerate(ev.EVENTS.items(), 1):
        w = ev.WEIGHTS.get(k, {})
        pick = lambda f: "; ".join([t[x] for x, n in sorted(w.items(), key=lambda q: -abs(q[1])) if f(n)][:6])  # noqa: E731  (six, as on the page)
        text = ["**Что происходит: ", ev.TELL[k] + "\n"]
        if w:
            text += ["**Обычно за: ", pick(lambda n: n >= 2) + ".\n"]
            if no := pick(lambda n: n <= -3):
                text += ["**Обычно против: ", no + ".\n"]
        rows.append([f"К{i}", "**" + name, text + ["**Чем проверить: ", ev.TESTS[k]], ""])
    table(["№", "Событие", "Текст страницы", "Верно? (+ / ? / как надо)"], rows, [1.3, 4.2, 14.0, 7.5], 10)
    d.add_page_break()
    d.add_heading("Часть 5. Какое исследование что видит", 2)
    table(["Исследование", "Как проводят", "Что видит", "Чего не видит", "Поправка"], [["**" + s[0], *s[1:], ""] for s in ev.STUDIES], [4.0, 7.6, 5.0, 5.4, 5.0], 10)
    d.add_paragraph()
    finish(d, QUESTIONS, out)


if __name__ == "__main__":
    if sys.argv[1] == "answers":
        print("\n".join("- " + x for x in answers()))
    else:
        build(Path(sys.argv[1]))
