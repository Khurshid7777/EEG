"""Third sheet for the physicians (about 90 minutes in three sittings): nerve conduction and needle EMG (increment 202).

    node scripts/nerve_doctor_pictures3.js docs/nerve_path.html PICS
    python scripts/nerve_doctor_sheet3.py docs/nerve_doctor_sheet3_ru.docx PICS
Cases first, without our answers; then the curves, the rules, the norms and the texts of the page."""
from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import nerve_enmg as enmg

H, P = enmg.HEALTHY, {k: p["v"] for k, p in enmg.presets().items()}
_two = lambda **k: {f"{a.replace('_', '.')}|{s}": v for a, v in k.items() for s in "LR"}  # noqa: E731
_needle = lambda s, **k: {f"needle.{m}|{s}": v for m, v in k.items()}  # noqa: E731
# show: nerves whose numbers are printed; "is" and "answer": what the page says, kept out of the sheet
CASES = [
    {"story": "Женщина 45 лет. По ночам немеют три первых пальца правой руки, трясёт кистью.", "show": ["median", "ulnar"], "v": P["wrist"], "is": ["median|R"], "answer": "срединный нерв на запястье справа, среднее"},
    {"story": "Мужчина 45 лет. Немеет и худеет левая кисть, мизинец не чувствует.", "show": ["ulnar", "median"], "v": P["elbow"], "is": ["ulnar|L"], "answer": "локтевой нерв у локтя слева"},
    {"story": "После долгой работы на корточках свисает правая стопа.", "show": ["fibular", "tibial", "sural"], "v": P["knee"], "is": ["fibular|R"], "answer": "малоберцовый нерв у колена справа"},
    {"story": "Свисает правая стопа, месяц назад сильно болела поясница.", "show": ["fibular", "tibial", "sural"], "v": P["root"], "is": ["L5|R"], "answer": "корешок L5 справа"},
    {"story": "Диабет 12 лет. Немеют обе стопы, жжёт по ночам.", "show": ["fibular", "tibial", "sural", "median", "ulnar"], "v": P["poly"], "is": ["poly"], "answer": "многие нервы, страдают сами волокна"},
    {"story": "Две недели нарастает слабость в ногах, теперь и в руках. Рефлексов нет.", "show": ["median", "ulnar", "fibular", "tibial", "sural"], "v": P["sheath"], "is": ["sheath"], "urgent": True, "answer": "многие нервы, страдает оболочка, срочно"},
    {"story": "Рука замёрзла по дороге в кабинет. Жалоба: немеют пальцы.", "show": ["median", "ulnar"], "v": P["cold"], "is": [], "answer": "вывода нет: согреть руку и измерить снова"},
    {"story": "Немеют пальцы правой руки по ночам, началось месяц назад. Чувствительность и сила в норме.", "show": ["median", "ulnar"], "v": P["early"], "is": ["median|R"], "answer": "срединный нерв на запястье справа, минимальное"},
    {"story": "Полгода худеют кисти, мышцы подёргиваются в руке и ноге. Чувствует всё.", "show": ["median", "ulnar", "fibular", "sural"], "v": {**P["neuron"], "needle.calf|R": "fasc"}, "is": ["neuron"], "answer": "двигательные нейроны или многие корешки"},
    {"story": "Два месяца трудно вставать со стула и поднимать руки. Болят бёдра.", "show": ["median", "fibular", "sural"], "v": {**P["muscle"], "needle.quadriceps|R": "fresh"}, "is": ["muscle"], "answer": "мышцы, поражение идёт сейчас"},
    {"story": "К вечеру двоится и опускаются веки, утром лучше.", "show": ["median", "ulnar", "sural"], "v": P["junction"], "is": ["junction"], "answer": "передача от нерва к мышце"},
    {"story": "Слабы бёдра, сухо во рту, после разминки силы ненадолго прибавляется. Много курит.", "show": ["median", "ulnar", "sural"], "v": P["release"], "is": ["release"], "answer": "выход сигнала из нерва (Ламберт-Итон)"},
    {"story": "Год назад стала неловкой походка, руки слабеют медленно. Рефлексов нет.", "show": ["median", "ulnar", "fibular", "sural"], "v": P["scatter"], "is": ["sheath"], "answer": "многие нервы, страдает оболочка"},
    {"story": "Проснулся с повисшей правой кистью: спал, положив руку на спинку стула.", "show": ["radial", "median", "ulnar"], "v": {**H, "radial.samp|R": 5, **_needle("R", wrist_ext="neuro", fing_ext="neuro", triceps="ok", biceps="ok", interossei="ok")}, "is": ["radial|R"], "answer": "лучевой нерв справа"},
    {"story": "Боль от поясницы по задней стороне левой ноги, не может встать на носок.", "show": ["tibial", "fibular", "sural"], "v": {**H, "h|L": 0, "h|R": 29}, "is": ["S1|L"], "answer": "корешок S1 слева, возможно"},
    {"story": "За ночь перекосило лицо справа, глаз не закрывается.", "show": ["median", "sural", "ulnar"], "v": P["face"], "is": ["facial|R"], "answer": "лицевой нерв справа, путь от мозга"},
    {"story": "Десятый день слабеют руки и ноги, немеют ладони. Стопы чувствуют хорошо.", "show": ["median", "ulnar", "sural", "fibular"], "v": P["sparing"], "is": ["sparing"], "urgent": True, "answer": "возможно острое воспаление нервов (Гийен-Барре), срочно"},
    {"story": "Полгода горят обе стопы, ходит хорошо, рефлексы есть.", "show": ["fibular", "tibial", "sural"], "v": dict(H), "is": [], "answer": "измеренное в норме; тонкие волокна это не исключает"},
    {"story": "Слабость и онемение левой руки после аварии две недели назад.", "show": ["median", "ulnar", "radial"], "v": {**H, "recent": "yes", "ssep_hand|L": "arm", **_needle("L", deltoid="fresh", biceps="neuro", triceps="neuro", interossei="neuro")}, "is": ["plexus|L"], "answer": "плечевое сплетение или нервы руки слева"},
    {"story": "Долго не может разжать кулак после рукопожатия, так с юности. Отец страдал тем же.", "show": ["median", "ulnar", "sural"], "v": P["myotonia"], "is": ["myotonia"], "answer": "миотония"},
]
CURVES = [("c_block", "обрыв проведения по пути"), ("c_scatter", "растянутый и рассыпанный ответ"), ("c_weak", "мало волокон, скорость почти цела"), ("c_elbow", "падение на локте"), ("c_rns", "падение при частой стимуляции"), ("c_effort", "рост после усилия"),
          ("c_myo", "игла: болезнь мышцы (запись)"), ("c_ok", "игла: норма (запись)"), ("c_neuro", "игла: болезнь нерва (запись)"), ("c_myot", "игла: миотония (рисунок)"), ("c_fresh", "игла: разряды в покое (рисунок)"), ("c_fasc", "игла: подёргивание (рисунок)")]
COLS = ["dml", "amp", "ampp", "cv", "cve", "ampe", "f", "dur", "durp", "samp", "scv", "slat", "ring", "palm"]
HEAD = {"dml": "Задержка, мс", "amp": "Ответ, мВ", "ampp": "Ответ с дальней точки", "cv": "Скорость, м/с", "cve": "Скорость на локте / у колена", "ampe": "Ответ выше локтя / колена", "f": "F-волна, мс", "dur": "Длительность, мс", "durp": "Длительность с дальней точки",
        "samp": "Чувств. ответ, мкВ", "scv": "Чувств. скорость", "slat": "Чувств. задержка", "ring": "Безымянный: разница с локтевым", "palm": "Ладонь: разница с локтевым"}
SAY = {"ok": "норма", "neuro": "потенциалы крупные и редкие", "myo": "потенциалы мелкие и частые", "fresh": "разряды в покое, потенциалы обычные", "fasc": "только подёргивания", "myot": "разряды ускоряются и замедляются"}
ru = lambda x: "нет ответа" if x == 0 else str(x).replace(".", ",")  # noqa: E731
SIDE = {"R": "справа", "L": "слева"}


def extra(c) -> tuple[list[str], set]:
    """Everything that is not a number of a nerve, in plain words."""
    v, out, seen = c["v"], [], {"rising", "recent"}
    nd = [(k, x) for k, x in v.items() if k.startswith("needle.")]
    if nd:
        out.append("Игла: " + "; ".join(f"{enmg.MUSCLES[k[7:-2]].lower()} {SIDE[k[-1]]}: {SAY[x]}" for k, x in nd) + ".")
    r = [(k, x) for k, x in v.items() if k.startswith("rns.")]
    if r:
        out.append("Частая стимуляция, падение ответа: " + ", ".join(f"{enmg.RNS[k[4:]].lower()} {ru(x)}%" for k, x in r) + ".")
    if "effort" in v:
        out.append(f"Ответ после усилия 10 секунд вырос на {ru(v['effort'])}%.")
    if any(k.startswith("h|") for k in v):
        out.append("H-рефлекс: " + ", ".join(f"{SIDE[s]} {ru(v['h|' + s])}" + (" мс" if v["h|" + s] else "") for s in "RL") + ".")
    if any(k.startswith("blink") for k in v):
        out += ["Мигательный рефлекс, раздражали " + SIDE[s] + ": " + ", ".join(f"{x[0]} {ru(v[f'blink.{k}|{s}'])}" for k, x in enmg.BLINK.items()) + "." for s in "RL"]
    for k, x in v.items():
        if k[:-2] in enmg.EP:
            out.append(f"{enmg.EP[k[:-2]][0]} {SIDE[k[-1]]}: {dict(enmg.EP[k[:-2]][1])[x]}.")
    seen |= {k for k in v if k.startswith(("needle.", "rns.", "effort", "h|", "blink")) or k[:-2] in enmg.EP}
    out.append(f"Возраст {v['age']}. Кисть {ru(v['temp_hand'])} °C, стопа {ru(v['temp_foot'])} °C." + (" Болеет меньше трёх недель." if v.get("recent") else ""))
    return out, seen | {"age", "temp_hand", "temp_foot", "dist"}


def shown(c) -> set:
    return extra(c)[1] | {f"{n}.{m}|{s}" for n in c["show"] for m in enmg.ROWS[n] for s in "LR"}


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
                    im, buf = Image.open(pics / f"{x[0]}.png").convert("RGB"), BytesIO()
                    im.thumbnail((900, 900))
                    im.quantize(64).save(buf, "PNG", optimize=True)
                    buf.seek(0)
                    run.add_picture(buf, width=Cm(x[1]))
                else:
                    run.text, run.bold, run.font.size = str(x), r == 0, Pt(size)
        return t

    lim = enmg.NORMS["preston"]["lim"]
    d.add_heading("Лист 3. ЭНМГ: нервы, мышцы и игла", 1)
    d.add_paragraph("Для врача, который делает или читает ЭНМГ. Это учебная страница, в лечении она не используется. Правила составила программа, врач их ещё не видел. Люди придуманы, имена не нужны.")
    p = d.add_paragraph()
    p.add_run("Нужно около полутора часов, удобно в три приёма: ").bold = True
    p.add_run("случаи (часть 1), кривые (часть 2), правила и тексты (части 3–5). Части 1 и 2 заполните первыми, не открывая страницу и не читая дальше: мы сравним ваши ответы с её ответами. Если времени мало, хватит случаев 1–9.")
    d.add_heading("Часть 1. Что показывает исследование?", 2)
    d.add_paragraph("Нормы в таблицах в основном из учебника Preston и Shapiro, остальные перечислены в части 3. Если ваши другие, решайте по своим и напишите об этом. Если вывода сделать нельзя, так и пишите: это тоже ответ. Не показанные нервы в норме или не измерены.")
    for i, c in enumerate(CASES, 1):
        d.add_heading(f"Случай {i}", 3)
        d.add_paragraph(c["story"]).paragraph_format.keep_with_next = True
        cols = [m for m in COLS if any(f"{n}.{m}|{s}" in c["v"] for n in c["show"] for s in "LR")]
        rows = []
        for n in c["show"]:
            rows.append([f"{enmg.NERVES[n]}, норма"] + [("≥ " if enmg.MEASURES[m][2] == "low" else "≤ ") + ru(lim[f"{n}.{m}"]) if f"{n}.{m}" in lim and m in enmg.ROWS[n] else "" for m in cols])
            rows += [[f"    {SIDE[s]}"] + [ru(c["v"][f"{n}.{m}|{s}"]) if f"{n}.{m}|{s}" in c["v"] else "" for m in cols] for s in "RL"]
        table(["Нерв", *(HEAD[m] for m in cols)], rows, [4.2] + [22.4 / len(cols)] * len(cols), 8, keep=True)
        d.add_paragraph(" ".join(extra(c)[0])).paragraph_format.keep_with_next = True
        t = table(["Где поражение и с какой стороны", "Волокна, оболочка или другое", "Срочно?", "Что ещё измерить"], [["\n", "", "", ""]], [9.6, 6.4, 3.2, 7.4])
        t.rows[0].cells[0].paragraphs[0].paragraph_format.keep_with_next = True
        d.add_paragraph().paragraph_format.space_after = Pt(0)
    d.add_page_break()
    d.add_heading("Часть 2. Что за кривая?", 2)
    d.add_paragraph("Три записи иглы настоящие (PhysioNet, Examples of Electromyograms, Open Data Commons Attribution v1.0), остальное программа нарисовала. Серый пунктир: здоровый нерв. Напишите, что это, и похоже ли на настоящую кривую.")
    table(["№", "Кривая", "Что это?", "Похоже на настоящую? Что поправить?"], [[f"К{i}", (k, 4.2 if k == "c_effort" else 7.6 if n.startswith("игла") or k == "c_rns" else 6.2), "", ""] for i, (k, n) in enumerate(CURVES, 1)], [1.1, 8.6, 8.2, 8.7])
    d.add_page_break()
    d.add_heading("Часть 3. Правила и пороги", 2)
    d.add_paragraph("Поставьте «+», «?» или впишите свою цифру. Первыми посмотрите строки «проверить»: им мы не нашли подтверждения.")
    word = {"статья": "прочитано в статье", "пересказ": "в пересказе", "проверить": "ПРОВЕРИТЬ"}
    table(["№", "Страница считает", "Откуда", "Уверенность", "Верно? (+ / ? / как надо)"], [[f"П{i}", c["rule"], c["source"], word[c["trust"]], ""] for i, c in enumerate(enmg.CRITERIA, 1)], [1.2, 10.2, 5.6, 2.8, 6.8])
    d.add_paragraph()
    d.add_heading("Часть 4. Нормы вашей лаборатории", 2)
    d.add_paragraph("Самое полезное для нас: впишите свои нормы, их можно внести на страницу. Где в столбце «Дакка» стоит «нет», число взято из других источников (часть 3). Прибор: ____________________   Расстояния (кисть / чувствительные): ____________________   Рост учитываете? ________")
    dh = enmg.NORMS["dhaka"]["lim"]
    table(["№", "Нерв", "Показатель", "Сейчас на странице", "Дакка, 2026", "Ваша норма"], [[f"Н{i}", enmg.NERVES[k.split(".")[0]], f"{enmg.MEASURES[k.split('.')[1]][0]}, {enmg.MEASURES[k.split('.')[1]][1]}", ("не ниже " if enmg.MEASURES[k.split(".")[1]][2] == "low" else "не выше ") + ru(x), "нет" if k in enmg.LATE else ru(dh[k]), ""]
                                                                                  for i, (k, x) in enumerate(lim.items(), 1)], [1.2, 4.2, 8.2, 3.6, 3.2, 6.2])
    d.add_page_break()
    d.add_heading("Часть 5. Что страница пишет", 2)
    d.add_paragraph("Верно ли, понятно ли, не опасно ли? «+», «?» или как надо.")
    table(["№", "Место", "Текст", "Верно? (+ / ? / как надо)"], [[f"Т{i}", a, b, ""] for i, (a, b) in enumerate(enmg.TEXT.values(), 1)], [1.2, 6.2, 11.0, 8.2])
    d.add_paragraph()
    d.add_paragraph("Когда страница молчит: пациент младше 18 лет; измерено меньше трёх нервов; рука холоднее 32 °C или нога холоднее 31 °C, либо температура не указана (замедление не учитывается); расстояния не подтверждены (задержки не учитываются). Правильно ли это? ______________________________")
    d.add_heading("Последние вопросы", 2)
    for q in ("Какого частого или опасного случая здесь не хватает?", "Каких измерений или критериев, которыми вы пользуетесь, здесь нет?", "Где страница может обмануть молодого врача?", "Что из этого вы стали бы смотреть на экране каждый день?"):
        d.add_paragraph(q, style="List Number").paragraph_format.keep_with_next = True
        d.add_paragraph("____________________________________________________________________________________________________")
    d.add_paragraph("Спасибо! Можно сфотографировать заполненный лист и прислать фото. Если можете, приложите один отчёт вашего прибора без имени пациента.")
    d.save(out)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
