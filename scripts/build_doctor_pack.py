"""One archive with everything to send to the physicians and the clinic, and without our answers (increment 209).

    python scripts/build_doctor_pack.py OUT.zip uchebnyy_primer.html dva_mesta_vrachu.png uchebnyy_protokol.pdf"""
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs"
EXTRA = ("uchebnyy_primer.html", "dva_mesta_vrachu.png", "uchebnyy_protokol.pdf")
LATER = "Открыть после листа/"
# folder, letter, files (path in the folder; the source is docs/NAME or one of EXTRA)
FOLDERS = [
    ("1 Неврологу", "letter_neurologist_nerve_sheet2_ru.md", ["nerve_doctor_sheet_ru.docx", "nerve_doctor_sheet2_ru.docx", LATER + "nerve_path.html"]),
    ("2 Врачу ЭНМГ", "letter_enmg_sheet3_ru.md", ["nerve_doctor_sheet3_ru.docx", LATER + "nerve_path.html"]),
    ("3 Врачу ЭЭГ", "letter_eeg_two_places_ru.md", ["dva_mesta_vrachu.png"]),
    ("4 Нейрофизиологу", "letter_neurophysiologist_signal_path.md", ["arm_path_example.png"]),
    ("5 Врачу, который проверит тексты", "letter_doctor_review_ru.md", ["case_dictionary_review.docx", "uchebnyy_primer.html", "uchebnyy_protokol.pdf"]),
    ("6 Клинике", "letter_clinic_retrospective_ru.md", ["ethics_synopsis_ru.docx", "technician_memo_ru.docx"]),
    ("7 Неврологу, вторым письмом", "letter_neurologist_sheet4_ru.md", ["nerve_doctor_sheet4_ru.docx", LATER + "nerve_path.html", LATER + "brain_film.html"]),
    ("8 Неврологу или нейрофизиологу, болезни", "letter_neurologist_sheet5_ru.md", ["nerve_doctor_sheet5_ru.docx", LATER + "nerve_path.html"]),
    ("9 Неврологу, приступы и обмороки", "letter_neurologist_sheet6_ru.md", ["nerve_doctor_sheet6_ru.docx", LATER + "nerve_path.html"]),
    ("10 Детскому неврологу или педиатру", "letter_child_neurologist_sheet7_ru.md", ["nerve_doctor_sheet7_ru.docx", LATER + "nerve_path.html"]),
]
GUIDE = [
    ("1 Неврологу", "Два листа, около 50 минут в разные дни", "Сначала листы, потом страница"), ("2 Врачу ЭНМГ", "Лист 3, около полутора часов в три приёма", "Попросите один отчёт прибора без имени"),
    ("3 Врачу ЭЭГ", "Одна картинка, несколько минут", "Приступ, разряды или помеха?"), ("4 Нейрофизиологу", "Четыре вопроса о вызванных потенциалах", "Попросите одно заключение без имени"),
    ("5 Врачу, который проверит тексты", "Тексты рабочей страницы ЭЭГ", "Может быть тот же невролог"), ("6 Клинике", "Письмо, краткое описание для этического комитета, памятка лаборанту", "Узнайте название прибора"),
    ("7 Неврологу, вторым письмом", "Лист 4, около часа", "Когда вернутся листы из папки 1"),
    ("8 Неврологу или нейрофизиологу, болезни", "Лист 5, около полутора часов в три приёма", "Не вместе с папкой 1. Лучше другому врачу"),
    ("9 Неврологу, приступы и обмороки", "Лист 6, около часа в два приёма", "Не вместе с папкой 1. Можно тому же неврологу, когда вернутся её листы"),
    ("10 Детскому неврологу или педиатру", "Лист 7, около 50 минут", "Можно отправить сразу: это другой врач"),
]


def docx_from_md(src: Path, out: Path) -> None:
    """Enough of Markdown for our letters: paragraphs, **bold**, numbered and bulleted lines, tables."""
    from docx import Document
    from docx.shared import Cm, Pt

    d = Document()
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(11)
    d.sections[0].left_margin = d.sections[0].right_margin = Cm(2)

    def put(p, text):
        for i, part in enumerate(re.split(r"\*\*", text.replace("`docs/", "").replace("`", ""))):
            p.add_run(part).bold = bool(i % 2)

    rows: list[list[str]] = []
    for line in [*src.read_text(encoding="utf-8").splitlines(), ""]:
        if line.startswith("|"):
            if not re.fullmatch(r"[|\s:-]+", line) or "-" not in line:
                rows.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        if rows:
            t = d.add_table(rows=0, cols=len(rows[0]), style="Table Grid")
            for r in rows:
                for c, x in zip(t.add_row().cells, r):
                    put(c.paragraphs[0], x)
            d.add_paragraph()
            rows = []
        if m := re.match(r"(\d+)\. (.*)", line):
            put(d.add_paragraph(), f"{m.group(1)}. {m.group(2)}")
        elif m := re.match(r"[*-] (.*)", line):
            put(d.add_paragraph(style="List Bullet"), m.group(1))
        elif line.strip():
            put(d.add_paragraph(), line.strip())
    d.save(out)


def guide(out: Path) -> None:
    from docx import Document
    from docx.shared import Cm, Pt

    d = Document()
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(11)
    d.add_heading("Кому и что отправить", 1)
    d.add_paragraph("Каждая папка для одного человека: письмо и вложения к нему. В письме впишите имя, дату и свой телефон там, где стоят [скобки].")
    t = d.add_table(rows=1, cols=4, style="Table Grid")
    for c, x in zip(t.rows[0].cells, ("Папка", "Что внутри", "Не забудьте", "Отправлено (дата)")):
        c.paragraphs[0].add_run(x).bold = True
    for a, b, c in GUIDE:
        for cell, x in zip(t.add_row().cells, (a, b, c, "")):
            cell.text = x
    for r in t.rows:
        for c, w in zip(r.cells, (4.2, 5.2, 4.4, 2.6)):
            c.width = Cm(w)
    d.add_heading("Порядок", 2)
    for x in ("Папки 1, 2 и 6 важнее остальных. Если сил мало, начните с них.", "Если невролог делает и ЭНМГ, пошлите папку 2 после того, как вернутся листы из папки 1.",
              "Страницу nerve_path.html можно послать сразу, но попросите открыть её только после листа. Ещё лучше послать её вторым письмом, когда лист вернётся."):
        d.add_paragraph(x, style="List Number")
    d.add_heading("Не отправляйте", 2)
    d.add_paragraph("Отчёты с нашими ответами: increment197_report.md, increment199_report.md, increment202_report.md, increment212_report.md, increment213_report.md, increment227_report.md, increment228_report.md, increment230_report.md, increment240_report.md, increment241_report.md, increment242_report.md, increment243_report.md, increment231_report.md. Иначе сравнение будет нечестным. В этом архиве их нет.")
    d.add_heading("Когда ответы придут", 2)
    d.add_paragraph("Пришлите мне фото или файл. Закройте имена пациентов, если они есть. Я сравню ответы с нашими и исправлю страницу там, где врач не согласен.")
    d.save(out)


def build(out: Path, extra: dict[str, Path]) -> None:
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        guide(Path(tmp) / "g.docx")
        z.write(Path(tmp) / "g.docx", "НАЧНИТЕ ЗДЕСЬ.docx")
        for folder, letter, files in FOLDERS:
            docx_from_md(D / letter, Path(tmp) / "l.docx")
            z.write(Path(tmp) / "l.docx", f"{folder}/Письмо.docx")
            for f in files:
                n = Path(f).name
                z.write(extra[n] if n in EXTRA else D / n, f"{folder}/{f}")


if __name__ == "__main__":
    build(Path(sys.argv[1]), dict(zip(EXTRA, map(Path, sys.argv[2:5]), strict=True)))
