"""Word sheet of the case-page dictionary for review by a doctor and an Uzbek speaker.

    PYTHONPATH=src python scripts/dictionary_review_sheet.py [docs/case_dictionary_review.docx]

Corrections are written into the last column and moved to configs/case_page_v1.yaml by hand."""
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurolens.outputs.case_dictionary import load_bedside, load_centers, load_dictionary, load_zones  # noqa: E402

FIELDS = (("title", "Название"), ("plain", "Простыми словами"), ("not_means", "Чего это не значит"),
          ("ask_neurologist", "Что уточнить неврологу"), ("term", "Термин"), ("principle", "Принцип"))
RELIABILITY = {"checked": "проверено", "partial": "проверено частично", "not_checked": "не проверено", "failed": "проверку не прошло"}
QUESTIONS = ("Отметки острых разрядов (детектор проверку не прошёл) и непериодические отметки с уверенностью ниже 0,5 не "
             "подтверждают симптом, а дают только «слабое совпадение». Согласны?",
             "Поиск приступов на рутинной ЭЭГ помечен «не проверено» (проверяли только на длительных записях). Согласны?",
             "Страница показывает выводы только для взрослой (от 18 лет) рутинной ЭЭГ. Согласны?",
             "Сопоставление пробы с отметкой ЭЭГ включено только для зрения: для движений и слуха связь на здоровых людях не подтвердилась, остальные центры не проверялись. Согласны?",
             "Какой находки или важного предупреждения здесь не хватает?")


def table(doc, rows, widths):
    t = doc.add_table(rows=len(rows), cols=len(widths))
    t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, (text, w) in enumerate(zip(row, widths)):
            c = t.cell(i, j)
            c.width = Mm(w)
            c.text = text
            if i == 0:
                c.paragraphs[0].runs[0].bold = True
    t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Mm(w)                            # the grid, not only the cells: LibreOffice reads this
    for row in t.rows[:-1]:                          # one table stays on one page
        for c in row.cells:
            c.paragraphs[0].paragraph_format.keep_with_next = True
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    head = OxmlElement("w:tblHeader")               # repeat the header row on every page
    head.set(qn("w:val"), "true")
    t.rows[0]._tr.get_or_add_trPr().append(head)
    return t


def build(path):
    d = load_dictionary()
    doc = Document()
    s = doc.sections[0]
    s.orientation, s.page_width, s.page_height = WD_ORIENT.LANDSCAPE, Mm(297), Mm(210)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(18)
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.styles["Normal"].font.name = "Arial"
    doc.add_heading("Проверка словаря «Страницы случая»", 0)
    doc.add_paragraph("Эти тексты видит невролог без подготовки по ЭЭГ. Они пока не проверены ни врачом, ни носителем узбекского языка.")
    doc.add_paragraph("Как заполнять: если текст верен, оставьте «Правку» пустой. Если нет, впишите новый текст целиком и пометьте язык "
                      "(RU или UZ). Главное правило: простые слова не должны звучать увереннее, чем позволяют данные.")
    doc.add_paragraph("Проверил врач: ______________________    Дата: ____________")
    doc.add_paragraph("Проверил узбекский текст: ______________________    Дата: ____________")
    for n, (code, e) in enumerate(d["entries"].items(), 1):
        doc.add_heading(f"{n}. {e['title']['ru']}  ({code})", 1)
        p = doc.add_paragraph(f"Надёжность на странице: {RELIABILITY[e['reliability']]}.   ☐ согласен   ☐ изменить: ____________")
        p.paragraph_format.keep_with_next = True
        table(doc, [("Поле", "Русский", "O‘zbekcha", "Правка")]
              + [(label, e[k]["ru"], e[k]["uz"], "") for k, label in FIELDS], (34, 80, 80, 67))
    doc.add_heading("Зоны головы (карта находок)", 1)
    table(doc, [("Зона", "Русский", "O‘zbekcha", "Правка")]
          + [(z["name"]["ru"] + " / " + z["name"]["uz"], z["does"]["ru"], z["does"]["uz"], "") for z in load_zones()["zones"].values()],
          (34, 80, 80, 67))
    doc.add_heading("Корковые центры", 1)
    for c in load_centers()["centers"].values():
        rows = [("Название", c["name"]), ("За что отвечает", c["does"])]
        rows += [("Примечание", c["note"])] if c["note"] else []
        rows += [("Проверка связи с ЭЭГ", c["evidence"]["result"])] if c["evidence"] else []
        table(doc, [("Поле", "Русский", "O‘zbekcha", "Правка")] + [(k, x["ru"], x["uz"], "") for k, x in rows], (34, 80, 80, 67))
        doc.add_paragraph()
    doc.add_heading("Пробы навыков", 1)
    doc.add_paragraph("Пробы написаны нами, лицензированные шкалы не использованы. Здесь показан вариант для левой зоны "
                      "(проверяется правая сторона тела); для правой зоны сторона меняется на левую. Проверьте выполнение, норму и место пробы.")
    for b in load_bedside()["tests"]:
        side = {"ru": "правой", "uz": "o‘ng"}
        table(doc, [("Поле", "Русский", "O‘zbekcha", "Правка")]
              + [(k, *(b[f][g].replace("{opp}", side[g]) for g in ("ru", "uz")), "") for f, k in (("name", "Проба"), ("do", "Что сделать"), ("normal", "Норма"))]
              + [("Зоны", *(", ".join(load_zones()["zones"][z]["name"][g] for z in b["zones"]) for g in ("ru", "uz")), "")], (34, 80, 80, 67))
        doc.add_paragraph()
    doc.add_heading("Вопросы к врачу", 1)
    table(doc, [("Вопрос", "Ответ")] + [(q, "") for q in QUESTIONS], (150, 111))
    doc.save(path)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "docs/case_dictionary_review.docx")
