"""Adds the teaching-mode tasks T7-T9 and comprehension questions P9-P12 to the usability pack (increment 95); idempotent.

    PYTHONPATH=src python scripts/extend_usability_pack.py docs/usability_pack
"""
import copy
import shutil
import sys
from pathlib import Path

from docx import Document
from openpyxl import load_workbook
from openpyxl.styles import Font

pack = Path(sys.argv[1]); root = Path(__file__).resolve().parents[1]
TASKS = [("T7", "Откройте «Демо_2_покой» и нажмите «Обучение». Скажите, какое состояние страница приписывает выбранному окну и откуда оно взято",
          "назвал состояние и источник; понял, что при пометке «допущение» состояние не измерено"),
         ("T8", "В режиме «Обучение» откройте карточку затылочной области и найдите «ловушки» для заднего доминирующего ритма",
          "нашёл карточку, пересказал хотя бы одну ловушку (дремота/возраст/задние медленные волны юности)"),
         ("T9", "В «Проверь себя» задайте вопрос по окну, ответьте и прочитайте значения по отделам",
          "ответил, прочитал значения по отделам, понял, что это учебный вопрос, а не оценка пациента")]
QS = [("П9", "Состояние окна, показанное в режиме «Обучение», — это измерение страницы?",
       "нет: берётся из гипнограммы/отметок проб; при пометке «допущение» не измерено"),
      ("П10", "Справочник «что ожидается» проверен неврологом?", "нет: не ревизован, страница об этом сообщает"),
      ("П11", "Верный ответ в «Проверь себя» означает, что у пациента норма?", "нет: учебный вопрос о максимуме диапазона, не оценка пациента"),
      ("П12", "Что означает пометка «допущение» рядом с состоянием окна?", "нет гипнограммы и отметок: предполагается бодрствование с закрытыми глазами, не измерено")]
NEWCRIT = ("Обучающий режим: успех задач T7–T9 — медиана ≥ 80 %; верные ответы П9–П12 ≥ 90 %; утверждение «состояние измерено страницей» или "
           "«справочник проверен/клинически одобрен» считается ложным толкованием.")

# 1) demos: the four pages are regenerated with the teaching mode, plus a dedicated teaching page
for pk, src in {"Демо_1_приступ": "regional_siena_seizure", "Демо_2_покой": "regional_eegmat_rest", "Демо_3_счёт": "regional_eegmat_task",
                "Демо_4_сон": "regional_hmc_sleep"}.items():
    shutil.copy(root / f"docs/demo/{src}.html", pack / f"{pk}.html")

# 2) protocol docx
f = pack / "01_Протокол_юзабилити.docx"
d = Document(f)
if not any("T7" in p.text for p in d.paragraphs) and not any(r.cells[0].text == "T7" for t in d.tables for r in t.rows):
    for p in d.paragraphs:
        if p.text.startswith("2. Задачи"):
            p.text = "2. Задачи (T1–T9), максимум 3 минуты на задачу"
        if p.text.startswith("3. Контрольные вопросы"):
            p.text = "3. Контрольные вопросы на понимание (П1–П12), по одному ответу"
    t = d.tables[0]
    for n, task, ok in TASKS:
        row = t.add_row().cells
        row[0].text, row[1].text, row[2].text = n, task, ok
    p8 = next(p for p in d.paragraphs if p.text.startswith("П8."))
    anchor = p8
    for n, q, a in QS:
        new = copy.deepcopy(anchor._p); anchor._p.addnext(new)
        from docx.text.paragraph import Paragraph
        np_ = Paragraph(new, anchor._parent)
        for r in np_.runs[1:]:
            r._r.getparent().remove(r._r)
        np_.runs[0].text = f"{n}. {q} (верно: {a})"
        anchor = np_
    crit = next(p for p in d.paragraphs if p.text.startswith("SUS-подобная оценка: медиана"))
    new = copy.deepcopy(crit._p); crit._p.addnext(new)
    cp = Paragraph(new, crit._parent)
    for r in cp.runs[1:]:
        r._r.getparent().remove(r._r)
    cp.runs[0].text = NEWCRIT
    for p in d.paragraphs:
        if p.text.startswith("participant,role"):
            p.text = p.text.replace("T6,", "T6,T7,T8,T9,").replace("P8,", "P8,P9,P10,P11,P12,")
    d.save(f)

# 3) participant form
f = pack / "02_Бланк_участника.docx"
d = Document(f)
if not any(r.cells[0].text == "T7" for t in d.tables for r in t.rows):
    t0, t1 = d.tables[0], d.tables[1]
    for n, task, ok in TASKS:
        c = t0.add_row().cells
        c[0].text, c[1].text, c[2].text = n, task, ok
    for n, q, a in QS:
        c = t1.add_row().cells
        c[0].text = f"{n}. {q}"
    for p in d.paragraphs:
        if p.text.startswith("Верные ответы на вопросы на понимание"):
            p.text += " " + " ".join(f"{n} {a};" for n, q, a in QS)
        if p.text.startswith("Критерии решения (заданы до сессий)"):
            p.text += " " + NEWCRIT
    d.save(f)

# 4) results workbook: new columns appended AFTER the existing ones (existing formulas are untouched)
f = pack / "03_Бланк_результатов.xlsx"
wb = load_workbook(f)
ws = wb["Ответы"]
if "T7" not in [c.value for c in ws[1]]:
    base = ws.max_column
    heads = ["T7", "T8", "T9", "P9", "P10", "P11", "P12", "teach_tasks_%", "teach_understanding_%"]
    for i, h in enumerate(heads, 1):
        c = ws.cell(1, base + i, h); c.font = Font(bold=True)
        ws.column_dimensions[c.column_letter].width = 16
    from openpyxl.utils import get_column_letter as L
    t7, t9, p9, p12 = (L(base + 1), L(base + 3), L(base + 4), L(base + 7))
    for r in range(2, ws.max_row + 1):
        ws.cell(r, base + 8, f'=IF(COUNTA({t7}{r}:{t9}{r})=0,"",COUNTIF({t7}{r}:{t9}{r},"да")/COUNTA({t7}{r}:{t9}{r})*100)')
        ws.cell(r, base + 9, f'=IF(COUNTA({p9}{r}:{p12}{r})=0,"",COUNTIF({p9}{r}:{p12}{r},"да")/COUNTA({p9}{r}:{p12}{r})*100)')
    it = wb["Итоги"]
    r0 = it.max_row + 1
    tt, tu = L(base + 8), L(base + 9)
    last = ws.max_row
    it.cell(r0, 1, "Обучающий режим: успех задач T7–T9, медиана по участникам, %")
    it.cell(r0, 2, f'=IFERROR(MEDIAN(Ответы!{tt}2:{tt}{last}),"")'); it.cell(r0, 3, "≥ 80")
    it.cell(r0 + 1, 1, "Обучающий режим: верные ответы П9–П12, среднее, %")
    it.cell(r0 + 1, 2, f'=IFERROR(AVERAGE(Ответы!{tu}2:{tu}{last}),"")'); it.cell(r0 + 1, 3, "≥ 90")
    hw = wb["Как заполнять"]
    hw.append(["T7–T9 и П9–П12 (обучающий режим): «да» или «нет» по критериям протокола; столбцы справа от comments, формулы уже есть."])
wb.save(f)

# 5) how-to
f = pack / "00_Как_провести.txt"
t = f.read_text(encoding="utf-8")
if "T7" not in t:
    t = t.replace("задачи T1-T6", "задачи T1-T9").replace("вопросы П1-П8", "вопросы П1-П12")
    t += ("\nОбучающий режим (задачи T7-T9, вопросы П9-П12)\n  Демо_2_покой.html (и остальные) содержат кнопку «Обучение». Справочник в нём НЕ ревизован неврологом - это нужно прямо проверить вопросами П10 и П12.\n"
          "  Если участник говорит «страница измерила состояние» или «справочник одобрен/проверен» - фиксируйте как ложное толкование независимо от процента.\n")
    f.write_text(t, encoding="utf-8")
print("ok")
