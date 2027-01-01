"""Fourth sheet for the physicians (about an hour, two sittings): urgency, hearing, everything together, the film (increment 213).

    node scripts/nerve_doctor_pictures4.js docs/brain_film.html PICS
    python scripts/nerve_doctor_sheet4.py docs/nerve_doctor_sheet4_ru.docx PICS
Questions first, without our answers; then the rules and texts of the page."""
from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path

import nerve_auto as auto
import nerve_ear as ear
import nerve_enmg as enmg
import nerve_whole as whole
from nerve_doctor_sheet import said
from nerve_doctor_sheet3 import SIDE, ru

HERE = Path(__file__).resolve().parent
# (set, id) of the blind cases of increment 212: the ones the page and the author of the case may judge differently, and some plain ones
URGENCY = [(2, 11), (1, 24), (1, 31), (2, 45), (2, 14), (2, 9), (1, 43), (1, 36), (1, 41), (2, 18), (1, 5), (2, 36), (2, 56), (2, 16)]
_h = lambda **k: {**ear.HEALTHY, **{a.replace("_R", "|R").replace("_L", "|L"): v for a, v in k.items()}}  # noqa: E731
# "is" and "answer": what the page says, kept out of the sheet
EARS = [
    {"story": "Мужчина 40 лет. Год хуже слышит правым ухом, в нём шумит.", "v": _h(iii_R=4.7, v_R=6.6, av_R=.3), "is": ["nerve|R"], "answer": "слуховой нерв или нижняя часть моста справа"},
    {"story": "Мужчина 40 лет. Двоится, шатает, слышит хорошо.", "v": _h(v_L=6.7, av_L=.25), "is": ["upper|L"], "answer": "мост или средний мозг слева"},
    {"story": "Мужчина 40 лет. Простуда, заложило правое ухо.", "v": _h(i_R=2.5, iii_R=4.7, v_R=6.6, ai_R=.15, av_R=.3), "is": ["ear|R"], "answer": "ухо справа"},
    {"story": "Женщина 35 лет. Немного хуже слышит левым ухом, голова не кружится.", "v": _h(age=35, sex="F", v_L=5.79, iii_L=3.7, v_R=5.35), "is": ["nerve|L"], "answer": "предположительно слуховой нерв слева: только разница пятых пиков"},
    {"story": "Мужчина 40 лет. Со вчерашнего дня не слышит правым ухом.", "v": _h(i_R=0, iii_R=0, v_R=0, ai_R=0, av_R=0, sudden="yes"), "is": ["silent|R"], "answer": "места не называет, срочно", "urgent": True},
    {"story": "Женщина 55 лет. Давно плохо слышит левым ухом.", "v": _h(age=55, sex="F", i_L=0, ai_L=0, iii_L=4.6, v_L=6.7), "is": ["unclear|L"], "answer": "ухо или путь к мозгу слева, различить нельзя"},
    {"story": "Мужчина 40 лет в реанимации, тело охлаждено.", "v": _h(cool="yes", i_L=1.8, iii_L=4.6, v_L=7.0, i_R=1.8, iii_R=4.6, v_R=7.0), "is": [], "answer": "вывода нет, пока человек не согрет"},
    {"story": "Мужчина 40 лет. Полгода шумит в левом ухе, слух по обычной проверке в норме.", "v": _h(), "is": [], "answer": "измеренное в норме; маленькую опухоль это не исключает"},
]
_A = auto.presets()
# kept apart from the examples of the page by other numbers or words where the name of the example would answer
PULSE = [
    {"story": "Мужчина 68 лет, темнеет в глазах, когда встаёт. Запоры, нюх пропал несколько лет назад.", "v": _A["release"]["v"], "is": ["release"], "answer": "нервы, которые держат давление"},
    {"story": "Мужчина 50 лет, третий день понос, кружится голова стоя.", "v": _A["fluid"]["v"], "is": ["fluid"], "answer": "мало жидкости, нервы отвечают"},
    {"story": "Женщина 24 лет, полгода колотится сердце, когда стоит, лёжа проходит.", "v": _A["race"]["v"], "is": ["race"], "answer": "пульс сильно учащается стоя, давление держится"},
    {"story": "Мужчина 62 лет, диабет 15 лет, обмороки стоя, сухие трещины на стопах.", "v": _A["wide"]["v"], "is": ["wide", "release", "vagal", "sweat"], "answer": "вегетативные нервы в нескольких местах"},
    {"story": "Юноша 22 лет, потемнело в глазах, когда резко вскочил.", "v": _A["early"]["v"], "is": [], "answer": "короткий провал, места нет"},
    {"story": "Мужчина 50 лет, год горят стопы, рефлексы и ЭНМГ в норме.", "v": _A["sweat"]["v"], "is": ["sweat"], "answer": "тонкие волокна к потовым железам"},
]
WHOLE = ["foot", "stem", "against", "two", "acute", "epilepsy", "feet", "stroke"]
FRAMES = ["blink", "alpha", "seizure", "spike"]
MODE = {"volt": "Цвет: напряжение под датчиком.", "alpha": "Цвет: сила волн 8–13 в секунду.", "delta": "Цвет: сила волн 1–4 в секунду.", "theta": "Цвет: сила волн 4–8 в секунду.", "beta": "Цвет: сила волн 13–30 в секунду."}
COLS = {"i": "Пик I, мс", "iii": "Пик III, мс", "v": "Пик V, мс", "i_iii": "I–III", "iii_v": "III–V", "i_v": "I–V", "ai": "Высота I, мкВ", "av": "Высота V, мкВ"}
WARNINGS = [
    ("Слабость, онемение, нарушение речи или зрения были и прошли", "скорая сразу"), ("Внезапно началось любое выпадение, двоение, шаткость; или головокружение с рвотой, не может стоять", "возможен инсульт, скорая"),
    ("Внезапная самая сильная в жизни головная боль", "возможно кровоизлияние, скорая"), ("Одно веко опущено, и двоится, или зрачок шире, или сильно болит голова", "пока не исключена аневризма"),
    ("Слабы обе ноги или обе руки, рефлексы снижены", "срочный осмотр, может отказать дыхание"), ("Слабость нарастает за дни, в любом порядке, или трудно дышать", "срочная помощь"),
    ("Устаёт к вечеру, и нарушены дыхание или речь", "возможен миастенический криз"), ("Не может помочиться, не держит мочу или стул, немеет промежность", "срочно МРТ всего позвоночника"),
    ("С одной стороны слабость, с другой не чувствуется боль", "возможна половина спинного мозга, срочно"), ("Узкий зрачок и опущенное веко, появились недавно", "исключить расслоение сонной артерии"),
    ("Конечность холодная, без пульса или распирает от боли", "скорая"), ("Был приступ", "скорая, если первый, дольше 5 минут или повторный без возвращения сознания"),
    ("Врач ответил «Всё это давно, и за последние недели ничего нового»", "часть предупреждений не показывается. Остаются: были и прошли, сильнейшая головная боль, головокружение с рвотой, дыхание, нарастание, моча, холодная конечность, одно веко"),
]


def stories() -> list[dict]:
    c = {n: {x["id"]: x for x in json.loads((HERE / f"nerve_urgent_cases{n}.json").read_text(encoding="utf-8"))} for n in (1, 2)}
    # the first set was written before the page asked «old, nothing new»; where the story says so, the question is answered
    return [{**c[n][i], "marks": {**c[n][i]["marks"], **({"old|M": "bad"} if (n, i) == (1, 36) else {})}} for n, i in URGENCY]


def pulse(v: dict) -> list[str]:
    """The numbers of pulse, pressure and sweat in plain words."""
    out = ["; ".join(f"{n}: {v['s' + t]}/{v['d' + t]}, пульс {v['h' + t]}" for t, n in (("0", "лёжа"), ("1", "стоя 1 минута"), ("3", "3 минуты"), ("10", "10 минут")) if f"s{t}" in v) + "."]
    out.append(f"Дыхание 6 раз в минуту, самый частый пульс к самому редкому: {ru(v['ei'])}. Натуживание: {ru(v['vr'])}. Проводимость кожи, мкСм: стопы {v['foot|R']} справа и {v['foot|L']} слева, кисти {v['hand|R']} и {v['hand|L']}.")
    out.append(f"Возраст {v['age']}. Ритм правильный, таблеток от давления и для сердца не принимает.")
    return out


def intervals(v: dict, s: str) -> dict:
    a = {k: v.get(f"{k}|{s}") for k in ("i", "iii", "v", "ai", "av")}
    d = lambda x, y: round(a[y] - a[x], 2) if a[x] and a[y] else ""  # noqa: E731
    return {**a, "i_iii": d("i", "iii"), "iii_v": d("iii", "v"), "i_v": d("i", "v")}


def results(p: dict) -> list[str]:
    """Everything known about the person of «Всё вместе», in plain words; every number that differs from a healthy one is shown."""
    out = ["Осмотр: " + said(p["marks"]) + "."]
    if "eeg" in p:
        e = p["eeg"]
        w = dict(whole.EEG["kind"])[e["kind"]]
        out.append("ЭЭГ: " + w + (f", {dict(whole.EEG['area'])[e['area']]} {dict(whole.EEG['side'])[e['side']]}" if "area" in e else "") + ".")
    if "enmg" in p:
        lim, by = enmg.NORMS["preston"]["lim"], {}
        for k, x in p["enmg"].items():
            if "|" in k and k.split(".")[0] in enmg.NERVES and enmg.HEALTHY.get(k) != x:
                n, m = k[:-2].split(".")
                by.setdefault(f"{enmg.NERVES[n].lower()} {SIDE[k[-1]]}", []).append(f"{enmg.MEASURES[m][0].lower()} {ru(x)}" + (f" (норма {'от' if enmg.MEASURES[m][2] == 'low' else 'до'} {ru(lim[k[:-2]])})" if k[:-2] in lim else ""))
        out.append("ЭНМГ: " + ("; ".join(f"{n}: {', '.join(v)}" for n, v in by.items()) + ". Остальные нервы в норме." if by else "проведение по нервам рук и ног в норме."))
    if "ear" in p:
        out.append("Слуховые потенциалы: " + "; ".join(f"{SIDE[s]} пики I, III, V: " + ", ".join(ru(p["ear"][f"{k}|{s}"]) for k in ("i", "iii", "v")) + " мс" for s in "RL") + ".")
    return out


def build(out: Path, pics: Path) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    from PIL import Image

    d = Document()
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(10)
    d.styles["Normal"].paragraph_format.space_after = Pt(4)
    sec = d.sections[0]
    sec.orientation, sec.page_width, sec.page_height = WD_ORIENT.LANDSCAPE, Cm(29.7), Cm(21)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(1.3)

    def table(head, rows, widths, size=10, keep=False):
        t = d.add_table(rows=1, cols=len(head), style="Table Grid")
        t.autofit = False
        for c, w in zip(t.columns, widths):
            c.width = Cm(w)
        for r, cells in enumerate([head, *rows]):
            row = t.rows[0] if r == 0 else t.add_row()
            flag = OxmlElement("w:cantSplit" if r else "w:tblHeader")
            flag.set(qn("w:val"), "true")
            row._tr.get_or_add_trPr().append(flag)
            for c, x, w in zip(row.cells, cells, widths):
                c.width = Cm(w)
                q = c.paragraphs[0]
                q.paragraph_format.space_after, q.paragraph_format.keep_with_next = Pt(0), keep
                run = q.add_run()
                if isinstance(x, tuple):
                    for name, width in x:
                        buf = BytesIO()
                        im = Image.open(pics / f"{name}.png").convert("RGB")
                        im.thumbnail((1100, 1100))
                        im.save(buf, "JPEG", quality=85)
                        buf.seek(0)
                        run.add_picture(buf, width=Cm(width))
                else:
                    run.text, run.bold, run.font.size = str(x), r == 0, Pt(size)
        return t

    def blank(head, widths):
        t = table(head, [["\n"] + [""] * (len(head) - 1)], widths)
        t.rows[0].cells[0].paragraphs[0].paragraph_format.keep_with_next = True
        d.add_paragraph().paragraph_format.space_after = Pt(0)

    d.add_heading("Лист 4. Срочно или нет, слух, всё вместе, фильм ЭЭГ, пульс и давление", 1)
    d.add_paragraph("Для невролога. Это учебные страницы, в лечении они не используются. Правила составила программа, врач их ещё не видел. Люди придуманы, имена не нужны.")
    p = d.add_paragraph()
    p.add_run("Нужно около часа, удобно в два приёма. ").bold = True
    p.add_run("Части 1–4 заполните первыми, не открывая страницы и не читая дальше: мы сравним ваши ответы с их ответами. Если времени мало, хватит частей 1 и 5. Что не ваша область (слух, ЭЭГ, пробы пульса), пропустите.")
    d.add_heading("Часть 1. Нужна ли помощь сегодня?", 2)
    d.add_paragraph("Поставьте «да», «нет» или «не знаю». Решайте по тому, что написано.")
    table(["№", "Человек", "Помощь сегодня?", "Почему, что ещё спросить"], [[f"А{i}", c["story"], "", ""] for i, c in enumerate(stories(), 1)], [1.2, 14.2, 3.4, 8.2])
    d.add_page_break()
    d.add_heading("Часть 2. Слуховые потенциалы ствола мозга", 2)
    d.add_paragraph("Щелчок 80 дБ над порогом слуха. «Нет» означает, что пика нет. В строке «предел» верхняя граница для этого пола и возраста (Sanfins, 2026). Если ваши нормы другие, решайте по своим.")
    for i, c in enumerate(EARS, 1):
        v = c["v"]
        d.add_heading(f"Запись {i}", 3)
        d.add_paragraph(c["story"]).paragraph_format.keep_with_next = True
        lim = ear.LIMITS[v["sex"]][1 if v["age"] >= 50 else 0]
        say = lambda x: "нет" if x == 0 else ru(x)  # noqa: E731
        table(["Ухо", *COLS.values()], [["предел"] + [ru(lim[k]) if k in lim else "" for k in COLS]] + [[SIDE[s]] + [say(intervals(v, s)[k]) for k in COLS] for s in "RL"], [3.0] + [3.0] * 8, 9, keep=True)
        d.add_paragraph().paragraph_format.keep_with_next = True
        blank(["Где искать и с какой стороны", "Срочно?", "Что сделать дальше"], [11.0, 3.4, 12.6])
    d.add_page_break()
    d.add_heading("Часть 3. Один человек, несколько исследований", 2)
    d.add_paragraph("Где искать причину, что с чем не сходится и чего не хватает?")
    people = whole.people()
    for i, k in enumerate(WHOLE, 1):
        d.add_heading(f"Человек {i}", 3)
        for x in results(people[k]):
            d.add_paragraph(x).paragraph_format.keep_with_next = True
        blank(["Где искать и с какой стороны", "Срочно?", "Что не сходится или не доказывает", "Что проверить следующим"], [8.0, 2.8, 8.2, 8.0])
    d.add_page_break()
    d.add_heading("Часть 4. Кадры фильма", 2)
    clips = json.loads((HERE / "film_clips.json").read_text(encoding="utf-8"))
    clips = clips.get("clips", clips)
    d.add_paragraph("Настоящие записи. Слева мозг, раскрашенный по датчикам, справа кривые той же записи. Это не источник в глубине, а то, что видят датчики.")
    table(["№", "Кадр", "Кривые, черта: этот миг", "Что это? Понятно ли, не обманывает ли?"], [[f"Ф{i}", ((f"f_{k}", 6.2),), ((f"t_{k}", 6.9),), MODE[clips[k]["mode"]]] for i, k in enumerate(FRAMES, 1)], [1.2, 6.7, 7.4, 11.7])
    d.add_page_break()
    d.add_heading("Пульс, давление и пот", 3)
    d.add_paragraph("Ещё шесть человек. Если вы этих проб не делаете, пропустите.")
    for i, c in enumerate(PULSE, 1):
        p = d.add_paragraph()
        p.add_run(f"Проба {i}. {c['story']}").bold = True
        p.paragraph_format.keep_with_next = True
        for x in pulse(c["v"]):
            d.add_paragraph(x).paragraph_format.keep_with_next = True
        blank(["О чём говорят пробы", "Срочно?", "Что сделать дальше"], [11.0, 3.4, 12.6])
    d.add_page_break()
    d.add_heading("Часть 5. Когда страница предупреждает «срочно»", 2)
    d.add_paragraph("Самая важная часть: пропуск здесь опасен, а лишняя тревога приучает не верить странице. Поставьте «+», «?» или как надо.")
    table(["№", "Что отмечено", "Страница пишет", "Верно? (+ / ? / как надо)"], [[f"С{i}", a, b, ""] for i, (a, b) in enumerate(WARNINGS, 1)], [1.2, 10.4, 7.6, 7.8])
    d.add_paragraph()
    d.add_paragraph("Какого срочного признака здесь не хватает? ______________________________________________________________________")
    d.add_heading("Часть 6. Правила и тексты о слухе", 2)
    word = {"статья": "прочитано в статье", "пересказ": "в пересказе", "проверить": "ПРОВЕРИТЬ"}
    table(["№", "Страница считает", "Откуда", "Уверенность", "Верно? (+ / ? / как надо)"], [[f"П{i}", c["rule"], c["source"], word[c["trust"]], ""] for i, c in enumerate(ear.CRITERIA, 1)], [1.2, 10.2, 5.8, 2.8, 7.0])
    d.add_paragraph()
    table(["№", "Место", "Текст страницы", "Верно? (+ / ? / как надо)"], [[f"Т{i}", a, b, ""] for i, (a, b) in enumerate(ear.TEXT.values(), 1)], [1.2, 6.2, 11.6, 8.0])
    d.add_paragraph()
    d.add_heading("Часть 7. Правила и тексты о пульсе, давлении и поте", 2)
    table(["№", "Страница считает", "Откуда", "Уверенность", "Верно? (+ / ? / как надо)"], [[f"Д{i}", c["rule"], c["source"], word[c["trust"]], ""] for i, c in enumerate(auto.CRITERIA, 1)], [1.2, 10.2, 5.8, 2.8, 7.0])
    d.add_paragraph()
    table(["№", "Место", "Текст страницы", "Верно? (+ / ? / как надо)"], [[f"В{i}", a, b, ""] for i, (a, b) in enumerate(auto.TEXT.values(), 1)], [1.2, 6.2, 11.6, 8.0])
    d.add_heading("Последние вопросы", 2)
    for q in ("Где эти страницы могут обмануть молодого врача?", "Какого частого или опасного случая здесь не хватает?", "Что из этого вы стали бы открывать сами?"):
        d.add_paragraph(q, style="List Number").paragraph_format.keep_with_next = True
        d.add_paragraph("____________________________________________________________________________________________________")
    d.add_paragraph("Спасибо! Можно сфотографировать заполненный лист и прислать фото.")
    d.add_paragraph("Записи в части 4, кусочки вырезаны: " + "; ".join(sorted({c["source"] for c in clips.values()})) + ".")
    d.save(out)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
