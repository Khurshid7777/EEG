"""Short sheet for a neurologist (15-20 minutes): python scripts/nerve_doctor_sheet.py OUT.docx

Every rule carries the marks that make the page say it: tests/test_nerve_doctor_sheet.py checks that the page really does.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nerve_exam as exam  # noqa: E402

# when, marks that show it
URGENT = [
    ("Внезапно, за минуты, ослабла рука, нога или половина лица", "sudden|M=bad fing_ext|L=bad"), ("Слабы сразу лицо и рука, даже если начало неизвестно", "smile|L=bad fing_abd|L=bad"), ("Нарушена речь", "speech|M=bad"),
    ("Немеет промежность или не держит моча", "saddle|M=bad"), ("Слабость нарастает днями снизу вверх в обеих ногах", "rising|M=bad foot_up|L=bad foot_up|R=bad"), ("Трудно дышать или глотать", "breath|M=bad"),
    ("Двоится, и пропали рефлексы с двух сторон", "diplopia|M=bad r_knee|L=low r_knee|R=low r_ankle|L=low r_ankle|R=low"), ("Симптом Бабинского с двух сторон или граница онемения на туловище", "babinski|L=bad babinski|R=bad"),
]
RULES = [
    ("Свисает кисть, пальцы не разгибаются, немеет тыл кисти у большого пальца; локоть разгибает, пальцы разводит", "Лучевой нерв", "wrist_ext|L=bad fing_ext|L=bad s_web|L=bad elb_ext|L=ok fing_abd|L=ok", "radial|L"),
    ("Свисает кисть, но при сжатии кулака поднимается; слабо и разведение пальцев; онемения нет", "Мозг, область руки", "wrist_ext|L=bad fing_ext|L=bad fing_abd|L=bad fist|L=bad s_web|L=ok", "brain_hand|R"),
    ("Немеют указательный и средний пальцы, слабеет большой; мизинец чувствует", "Срединный нерв", "s_index|L=bad s_middle|L=bad thumb_abd|L=bad s_little|L=ok", "median|L"),
    ("Немеет мизинец, слабо разведение пальцев; внутренняя сторона предплечья чувствует", "Локтевой нерв", "s_little|L=bad fing_abd|L=bad s_inner_arm|L=ok", "ulnar|L"),
    ("То же, но немеет и внутренняя сторона предплечья, слабо поднимается большой палец", "Нижняя часть плечевого сплетения или корешок C8", "s_little|L=bad fing_abd|L=bad s_inner_arm|L=bad thumb_abd|L=bad", "plexus_low|L"),
    ("Слаб трицепс, снижен его рефлекс, немеет средний палец, наклон головы отдаёт в руку", "Корешок C7", "elb_ext|L=bad r_triceps|L=low s_middle|L=bad spurling|L=bad", "C7|L"),
    ("Стопа не поднимается, немеет её тыл; поворот внутрь и отведение бедра сильные", "Малоберцовый нерв", "foot_up|L=bad toe_up|L=bad s_foot_top|L=bad foot_in|L=ok hip_abd|L=ok", "fibular|L"),
    ("Стопа не поднимается, слабы ещё поворот внутрь и отведение бедра", "Корешок L5", "foot_up|L=bad toe_up|L=bad foot_in|L=bad hip_abd|L=bad s_foot_top|L=bad", "L5|L"),
    ("Стопа не поднимается, ахиллов рефлекс живой, есть симптом Бабинского", "Мозг, область ноги", "foot_up|L=bad toe_up|L=bad r_ankle|L=high babinski|L=bad", "brain_leg|R"),
    ("Слаба вся половина лица вместе со лбом", "Лицевой нерв", "brow|L=bad eye|L=bad smile|L=bad", "facial|L"),
    ("Слабы угол рта и кисть, лоб сильный", "Мозг, область лица", "smile|L=bad brow|L=ok eye|L=ok fing_abd|L=bad", "brain_face|R"),
    ("Немеют обе стопы, снижены оба ахилловых рефлекса", "Полиневропатия", "s_sole|L=bad s_sole|R=bad r_ankle|L=low r_ankle|R=low vibration|L=bad vibration|R=bad", "poly"),
    ("Не встаёт со стула, слабы плечи и бёдра с двух сторон, чувствительность в норме", "Мышцы", "chair|M=bad sh_abd|L=bad sh_abd|R=bad hip_flex|L=bad hip_flex|R=bad s_sole|L=ok s_sole|R=ok", "muscle"),
    ("К вечеру двоится и опускаются веки", "Миастения", "fatigue|M=bad diplopia|M=bad ptosis|L=bad ptosis|R=bad", "junction"),
]
CASES = [21, 22, 58, 40, 59, 20]          # three plain ones and three that look like something else
VALUES = {"power": {"ok": "норма", "bad": "слабо"}, "sense": {"ok": "норма", "bad": "снижена"}, "reflex": {"ok": "норма", "low": "снижен", "high": "оживлён"}, "sign": {"ok": "нет", "bad": "есть"}}


def marks(text: str) -> dict:
    return dict(w.split("=") for w in text.split())


def said(m: dict) -> str:
    out = []
    for k, v in m.items():
        t, s = k.split("|")
        name, kind = (exam.MIDLINE[t][0], "sign") if s == "M" else (exam.TESTS[t][2], exam.TESTS[t][0])
        out.append(f"{name[0].lower() + name[1:]}{'' if s == 'M' else ' слева' if s == 'L' else ' справа'}: {VALUES[kind][v]}")
    return "; ".join(out)


def build(out: Path) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    d = Document()
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(10.5)
    d.styles["Normal"].paragraph_format.space_after = Pt(4)
    s = d.sections[0]
    s.orientation, s.page_width, s.page_height = WD_ORIENT.LANDSCAPE, Cm(29.7), Cm(21)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(1.6)

    def table(head, rows, widths):
        t = d.add_table(rows=1, cols=len(head), style="Table Grid")
        t.autofit = False
        for c, w in zip(t.columns, widths):
            c.width = Cm(w)
        for r, cells in enumerate([head, *rows]):
            row = t.rows[0] if r == 0 else t.add_row()
            flag = OxmlElement("w:cantSplit" if r else "w:tblHeader")
            flag.set(qn("w:val"), "true")
            row._tr.get_or_add_trPr().append(flag)
            for c, text, w in zip(row.cells, cells, widths):
                c.width = Cm(w)
                run = c.paragraphs[0].add_run(text)
                run.bold = r == 0
        d.add_paragraph()

    d.add_heading("Проверка правил «нерв или мозг»", 1)
    d.add_paragraph("Мы делаем учебную страницу: врач отмечает результаты осмотра, а она подсказывает, где искать причину. Это прототип, в лечении он не используется. Правила составила программа по общеизвестным сведениям, врач их ещё не видел.")
    p = d.add_paragraph()
    p.add_run("Нужно 15–20 минут. ").bold = True
    p.add_run("Если верно, поставьте «+». Если нет, напишите коротко, как надо. Не уверены — поставьте «?». Важнее всего часть 1 и часть 2. Имена врача и пациентов не нужны.")
    d.add_heading("Часть 1. Шесть случаев: где бы искали вы?", 2)
    d.add_paragraph("Заполните эту часть первой, до правил. Ответ страницы здесь намеренно не показан: мы сравним его с вашим. Люди придуманы.")
    all_cases = {c["id"]: c for c in json.loads((HERE / "nerve_cases.json").read_text(encoding="utf-8"))}
    table(["№", "Случай и осмотр", "Где искать (место и сторона)", "Срочно? да / нет", "Чего не хватает в осмотре"],
          [[str(i), all_cases[k]["story"] + "\nОсмотр: " + said(all_cases[k]["marks"]) + ".", "", "", ""] for i, k in enumerate(CASES, 1)], [0.9, 12.6, 5.0, 2.3, 5.6])
    d.add_heading("Часть 2. Когда страница пишет «срочно»", 2)
    table(["№", "Признак", "Верно? (+ / ? / как надо)"], [[f"С{i}", a, ""] for i, (a, _) in enumerate(URGENT, 1)], [1.2, 13.2, 12.0])
    d.add_paragraph("Какого срочного признака здесь не хватает? ______________________________________________________________________")
    d.add_heading("Часть 3. Правила", 2)
    table(["№", "Что нашли", "Страница пишет: искать здесь", "Верно? (+ / ? / как надо)"], [[f"П{i}", a, b, ""] for i, (a, b, _, _) in enumerate(RULES, 1)], [1.2, 11.6, 5.2, 8.4])
    d.add_heading("Часть 4. Три вопроса", 2)
    for q in ("Какая ошибка такой подсказки была бы самой опасной?", "Кому она пригодилась бы: неврологу, терапевту, фельдшеру, студенту? Или никому?", "Можно ли назвать вашу специальность и стаж в отчёте, без имени?"):
        d.add_paragraph(q, style="List Number").paragraph_format.keep_with_next = True
        d.add_paragraph("____________________________________________________________________________________________________")
    d.add_paragraph("Спасибо! Все карточки нервов, пробы и болезни можно проверить на самой странице, вкладка «Проверка врачом». Это дольше и не обязательно.")
    d.save(out)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
