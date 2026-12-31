"""One-page memo for the person who records the EEG (increment 205): python scripts/technician_memo.py docs/technician_memo_ru.docx

The marker words are those of ``layer3_features.procedures``; the numbers are those of ``layer1_ingest.file_check``."""
import sys

MARKS = [("eyes_closed", "глаза закрыты", "каждый раз, когда человек закрыл глаза"), ("eyes_open", "глаза открыты", "каждый раз, когда открыл"),
         ("hv_start", "ГВ", "начало глубокого дыхания"), ("hv_end", "ГВ конец", "когда человек снова дышит обычно"), ("photic", "ФС 6 Гц", "каждая частота вспышек: своё число")]
FREE = ["моргает", "движение", "говорит", "дремлет", "поправлен P4"]
BEFORE = ["19 электродов на своих местах и канал ЭКГ.", "Сопротивление каждого электрода проверено, по регламенту не выше 5–10 кОм.",
          "Посмотрите на запись минуту. Один электрод прыгает или шумит: поправьте его сейчас, а не потом.", "Частота записи не меньше 200 Гц.",
          "Возраст и лекарства, особенно успокоительные, записаны."]
DURING = ["Пишите не меньше 20 минут, большую часть спокойно, с закрытыми глазами.", "Попросите расслабить лоб и челюсть, не говорить, не жевать.",
          "Первую минуту пусть человек посидит спокойно: шумное начало мешает программе искать приступы.", "Электрод испортился по ходу: поправьте и поставьте метку.",
          "Делать ли глубокое дыхание и вспышки, решает врач."]
AFTER = ["Сохраните всю запись целиком, лучше в EDF+, вместе с метками.", "Без фильтров просмотра и не в виде монтажа с экрана.", "В имени файла и внутри него нет фамилии."]


def build(out: str) -> None:
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor

    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(1.8)
    s.top_margin, s.bottom_margin = Cm(1.3), Cm(1.2)
    st = d.styles["Normal"]
    st.font.name, st.font.size, st.paragraph_format.space_after = "Calibri", Pt(12.5), Pt(3)

    def head(t, size=14):
        p = d.add_paragraph()
        p.paragraph_format.space_before, p.paragraph_format.keep_with_next = Pt(7), True
        r = p.add_run(t)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(size), RGBColor(0x1D, 0x35, 0x57)

    head("Памятка: как записать ЭЭГ, которую легко читать", 18)
    d.add_paragraph("Программу часто сбивают плохой электрод, моргание и пробы без меток. Это можно поправить при записи. Порядок вашего отделения и указания врача важнее этой памятки.")
    for title, items in (("До записи", BEFORE), ("Во время записи", DURING)):
        head(title)
        for x in items:
            d.add_paragraph("☐  " + x)
    head("Метки: пишите именно так")
    t = d.add_table(rows=1, cols=2, style="Table Grid")
    for r, (a, b) in enumerate([("Метка", "Когда ставить"), *[(x, y) for _, x, y in MARKS], (", ".join(FREE), "своими словами: это прочтёт врач")]):
        row = t.rows[0] if r == 0 else t.add_row()
        for c, x, w in zip(row.cells, (a, b), (6.4, 11.0)):
            c.width = Cm(w)
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
            run = c.paragraphs[0].add_run(x)
            run.bold = r == 0 or (w == 6.4 and r <= len(MARKS))
    d.add_paragraph("Другие слова программа может не узнать.").paragraph_format.space_before = Pt(3)
    head("Похоже на приступ")
    p = d.add_paragraph()
    p.add_run("Сразу зовите врача. ").bold = True
    p.add_run("Поставьте метку «приступ» и, если это не мешает помощи, запишите время начала и конца, что делали руки, лицо и глаза, отвечал ли человек.")
    head("После записи")
    for x in AFTER:
        d.add_paragraph("☐  " + x)
    d.save(out)


if __name__ == "__main__":
    build(sys.argv[1])
