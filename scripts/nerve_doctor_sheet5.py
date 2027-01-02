"""Fifth sheet for the physicians (about an hour and a half, three sittings): drawings, the common line, 24 cards (increment 231).

    node scripts/nerve_doctor_pictures5.js docs/nerve_path.html PICS
    python scripts/nerve_doctor_sheet5.py docs/nerve_doctor_sheet5_ru.docx PICS
Questions first, without our answers; then the texts of the page."""
from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path

import nerve_enmg as enmg
import nerve_line as line
from nerve_doctor_sheet3 import SIDE
from nerve_doctor_sheet4 import results
from nerve_syndromes import SYNDROMES

HERE = Path(__file__).resolve().parent
BY = {s["draw"]["kind"]: s for s in SYNDROMES}
# (drawing, what is told about the person); the answer is the name of the card
DRAWINGS = [("sw", "Девочка 6 лет, в школе «не слушает». Запись при глубоком дыхании."), ("lpd", "Мужчина 48 лет, второй день странно себя ведёт и путает слова."), ("vep", "Женщина 29 лет. Ответ на шахматный узор, каждый глаз отдельно."),
            ("hyps", "Мальчик 6 месяцев, перестал улыбаться."), ("lems", "Мужчина 62 лет, тяжело вставать. Ответ мышцы кисти на одиночный ток."), ("tri", "Мужчина 57 лет, вялый, путает день и ночь."),
            ("pnes", "Женщина 24 лет, лежит с закрытыми глазами, трясутся руки, не отвечает."), ("block", "Мужчина 41 года, шесть лет слабеет кисть. Раздражали один и тот же нерв."), ("pd", "Мужчина 66 лет. Датчик на мышце предплечья."),
            ("edb", "Женщина 21 года, неделю не спит, видит то, чего нет, был судорожный приступ."), ("myot", "Женщина 33 лет, не сразу отпускает дверную ручку."), ("ncse", "Женщина 71 года, после судорог вторые сутки не приходит в себя.")]
PATHS = [5, 12, 9, 14, 16, 20]                  # blind cases of increment 227; the page is wrong in 12


def people() -> list[dict]:
    c = {x["id"]: x for x in json.loads((HERE / "nerve_line_cases2.json").read_text(encoding="utf-8"))}
    return [c[i] for i in PATHS]


def facts(c: dict) -> list[str]:
    """Everything known about the person in plain words."""
    v = c["enmg"]
    out = results({"marks": c["marks"], **({"eeg": c["eeg"]} if c["eeg"] else {}), **({"enmg": {**enmg.HEALTHY, **v}} if c["enmg_done"] else {})})
    kind = dict(enmg.NEEDLE)
    if nd := [f"{enmg.MUSCLES[k[7:-2]].lower()} {SIDE[k[-1]]}: {kind[x]}" for k, x in v.items() if k.startswith("needle.")]:
        out.append("Игла: " + "; ".join(nd) + ".")
    if r := [f"{enmg.RNS[k[4:]].lower()}: ответ падает на {x} %" for k, x in v.items() if k.startswith("rns.")]:
        out.append("Частая стимуляция: " + "; ".join(r) + ".")
    if e := [f"{enmg.EP[k[:-2]][0].lower()} {SIDE[k[-1]]}: {dict(enmg.EP[k[:-2]][1])[x]}" for k, x in v.items() if k.startswith(("ssep", "vep"))]:
        out.append("Вызванные потенциалы: " + "; ".join(e) + ".")
    for k, x in c["line"].items():
        out.append(f"Магнитная стимуляция, {'рука' if 'hand' in k else 'нога'} {SIDE[k[-1]]}: {dict(line.TMS)[x]}.")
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

    def table(head, rows, widths, size=10):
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
                q.paragraph_format.space_after = Pt(0)
                for part in x if isinstance(x, list) else [x]:
                    run = q.add_run()
                    if isinstance(part, tuple):                     # (picture, width)
                        buf = BytesIO()
                        im = Image.open(pics / f"{part[0]}.png").convert("RGB")
                        im.thumbnail((1100, 1100))
                        im.save(buf, "JPEG", quality=85)
                        buf.seek(0)
                        run.add_picture(buf, width=Cm(part[1]))
                    else:
                        bold = r == 0 or str(part).startswith("**")
                        run.text, run.bold, run.font.size = str(part).removeprefix("**"), bold, Pt(size)
        return t

    d.add_heading("Лист 5. Чертежи, общий путь от мышцы до мозга, 24 болезни", 1)
    d.add_paragraph("Для невролога или нейрофизиолога. Это учебная страница, в лечении она не используется. Тексты и чертежи составила программа, врач их ещё не видел. Люди придуманы.")
    p = d.add_paragraph()
    p.add_run("Нужно около полутора часов, удобно в три приёма. ").bold = True
    p.add_run("Части 1 и 2 заполните первыми, не открывая страницу и не читая дальше: мы сравним ваши ответы с её ответами. Если времени мало, хватит частей 1 и 3. Что не ваша область, пропустите.")
    d.add_heading("Часть 1. Что это за картина?", 2)
    d.add_paragraph("Кривые нарисованы по формуле, это не записи больных. В ЭЭГ отклонение вверх означает минус, в остальных кривых плюс. Если картина нарисована неправдоподобно, так и напишите: это тоже важно.")
    table(["№", "Человек и кривая", "Что это, о чём думаете?", "Срочно?", "Похоже ли на настоящее?"], [[f"Р{i}", [t + "\n", ("q_" + k, 11.5)], "", "", ""] for i, (k, t) in enumerate(DRAWINGS, 1)], [1.2, 12.2, 6.6, 2.2, 4.8])
    d.add_page_break()
    d.add_heading("Часть 2. Где на пути от мышцы до мозга?", 2)
    d.add_paragraph("Назовите один участок, если можете: мышца, соединение нерва с мышцей, нерв, сплетение, корешок, спинной мозг, ствол мозга, большой мозг. Если по этим данным назвать нельзя, напишите, чего не хватает.")
    table(["№", "Человек", "Участок", "Срочно?", "Чего не хватает"], [[f"У{i}", ["**" + c["story"] + "\n", "\n".join(facts(c))], "", "", ""] for i, c in enumerate(people(), 1)], [1.2, 14.6, 4.2, 2.2, 4.8], 9)
    d.add_page_break()
    d.add_heading("Часть 3. Карточки болезней", 2)
    d.add_paragraph("Прочтите и исправьте. Важнее всего строка «Не ждать»: чего там не хватает и что лишнее? Если всё верно, поставьте «+». Лечение и прогноз на странице не описываются намеренно.")
    rows = []
    for i, s in enumerate(SYNDROMES, 1):
        text = ["**Не ждать: ", s["alert"] + "\n", "**Как выглядит: ", s["typical"] + "\n", "**Чем подтверждают: ", s["proof"] + ".\n", "**ЭЭГ: ", s["eeg"] + "\n", "**ЭНМГ: ", s["enmg"] + "\n", "**С чем путают: ", s["twin"]]
        rows.append([f"Б{i}", ["**" + s["name"] + (" (срочно)" if s["urgent"] else "") + "\n", f"Начало: {s['onset']}.\n", ("n_" + s["draw"]["kind"], 7.6), "\n" + s.get("cap", "")], text, ""])
    table(["№", "Болезнь и чертёж", "Текст страницы", "Верно? (+ / ? / как надо)"], rows, [1.2, 8.2, 11.6, 6.0], 9)
    d.add_page_break()
    d.add_heading("Часть 4. Кто какой участок видит", 2)
    d.add_paragraph("«+» значит, что исследование видит этот участок. Зачеркните лишнее, допишите недостающее.")
    ks = [k for k, x in line.STUDIES.items() if k != "exam" and set(x["sees"]) & set(line.STATIONS)]
    table(["Участок", *(line.STUDIES[k]["name"] for k in ks)], [[line.STATIONS[st], *("+" if st in line.STUDIES[k]["sees"] else "" for k in ks)] for st in reversed(line.STATIONS)], [4.6, *[2.8] * len(ks)])
    d.add_paragraph()
    d.add_heading("Часть 5. Что исследования говорят вместе и когда ещё рано", 2)
    table(["№", "Страница пишет", "Верно? (+ / ? / как надо)"], [[f"В{i}", x, ""] for i, x in enumerate([*line.PAIRS.values(), *(t["text"] for t in line.TIME.values())], 1)], [1.2, 17.0, 8.8])
    d.add_heading("Последние вопросы", 2)
    for q in ("Какой чертёж или текст может обмануть молодого врача?", "Какой частой или опасной болезни здесь не хватает?", "Помогает ли общий путь понять, какое исследование выбрать, или только путает?"):
        d.add_paragraph(q, style="List Number").paragraph_format.keep_with_next = True
        d.add_paragraph("____________________________________________________________________________________________________")
    d.add_paragraph("Спасибо! Можно сфотографировать заполненный лист и прислать фото.")
    d.save(out)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
