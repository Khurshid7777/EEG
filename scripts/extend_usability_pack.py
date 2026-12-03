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

# ---------------- Phase 3 (increment 109): mechanism panel, brain schematic, export; tasks T10-T12, questions P13-P16 ----------------
TASKS3 = [("T10", "В режиме «Обучение» откройте «Мозг-схему», переключите вид (сверху / левое / правое полушарие) и найдите область с наибольшим значением",
           "переключил вид, назвал область; понял, что схема условная и не показывает источник"),
          ("T11", "В блоке «Механизмы» откройте «Веретёна сна» и скажите, что на странице измерено нами, а что — учебник",
           "прочитал метку доказательности («подтверждено нами / учебник / не установлено») и назвал, что она означает"),
          ("T12", "Сохраните текущий вид как PNG и откройте печать (PDF); найдите на картинке оговорку «не локализация источника»",
           "получил файл PNG, открыл печать, нашёл оговорку")]
QS3 = [("П13", "Окрашенная область на мозг-схеме — это место, где находится источник активности?", "нет: это значение по ячейке «доля × полушарие» по скальповым электродам; источник не локализуется"),
       ("П14", "Что означает метка «подтверждено нами» у карточки механизма?", "измерено на названных наборах данных; клиническая валидность не доказана"),
       ("П15", "Схема таламо-кортикального контура объясняет причину изменений у данного пациента?", "нет: учебная схема общего механизма; причину у пациента не определяет"),
       ("П16", "Карточки механизмов проверены неврологом?", "нет: не ревизованы, страница об этом сообщает")]
NEWCRIT3 = ("Схема механизмов и экспорт: успех задач T10–T12 — медиана ≥ 80 %; верные ответы П13–П16 ≥ 90 %; утверждение «окрашенная область — источник» или "
            "«карточки проверены неврологом» считается ложным толкованием.")
from docx.text.paragraph import Paragraph as _P
f = pack / "01_Протокол_юзабилити.docx"
d = Document(f)
if not any(r.cells[0].text == "T10" for t in d.tables for r in t.rows):
    for p in d.paragraphs:
        if p.text.startswith("2. Задачи"):
            p.text = "2. Задачи (T1–T12), максимум 3 минуты на задачу"
        if p.text.startswith("3. Контрольные вопросы"):
            p.text = "3. Контрольные вопросы на понимание (П1–П16), по одному ответу"
    for n, task, ok in TASKS3:
        row = d.tables[0].add_row().cells
        row[0].text, row[1].text, row[2].text = n, task, ok
    anchor = next(p for p in d.paragraphs if p.text.startswith("П12."))
    for n, q, a in QS3:
        new = copy.deepcopy(anchor._p); anchor._p.addnext(new)
        np_ = _P(new, anchor._parent)
        for r in np_.runs[1:]:
            r._r.getparent().remove(r._r)
        np_.runs[0].text = f"{n}. {q} (верно: {a})"
        anchor = np_
    crit = next(p for p in d.paragraphs if p.text.startswith("Обучающий режим: успех"))
    new = copy.deepcopy(crit._p); crit._p.addnext(new)
    cp = _P(new, crit._parent)
    for r in cp.runs[1:]:
        r._r.getparent().remove(r._r)
    cp.runs[0].text = NEWCRIT3
    for p in d.paragraphs:
        if p.text.startswith("participant,role"):
            p.text = p.text.replace("T9,", "T9,T10,T11,T12,").replace("P12,", "P12,P13,P14,P15,P16,")
    d.save(f)
f = pack / "02_Бланк_участника.docx"
d = Document(f)
if not any(r.cells[0].text == "T10" for t in d.tables for r in t.rows):
    for n, task, ok in TASKS3:
        c = d.tables[0].add_row().cells
        c[0].text, c[1].text, c[2].text = n, task, ok
    for n, q, a in QS3:
        d.tables[1].add_row().cells[0].text = f"{n}. {q}"
    for p in d.paragraphs:
        if p.text.startswith("Верные ответы на вопросы на понимание"):
            p.text += " " + " ".join(f"{n} {a};" for n, q, a in QS3)
        if p.text.startswith("Критерии решения (заданы до сессий)"):
            p.text += " " + NEWCRIT3
    d.save(f)
f = pack / "03_Бланк_результатов.xlsx"
wb = load_workbook(f)
ws = wb["Ответы"]
if "T10" not in [c.value for c in ws[1]]:
    from openpyxl.utils import get_column_letter as L
    base = ws.max_column
    heads = ["T10", "T11", "T12", "P13", "P14", "P15", "P16", "mech_tasks_%", "mech_understanding_%"]
    for i, h in enumerate(heads, 1):
        c = ws.cell(1, base + i, h); c.font = Font(bold=True); ws.column_dimensions[c.column_letter].width = 16
    t10, t12, p13, p16 = (L(base + 1), L(base + 3), L(base + 4), L(base + 7))
    for r in range(2, ws.max_row + 1):
        ws.cell(r, base + 8, f'=IF(COUNTA({t10}{r}:{t12}{r})=0,"",COUNTIF({t10}{r}:{t12}{r},"да")/COUNTA({t10}{r}:{t12}{r})*100)')
        ws.cell(r, base + 9, f'=IF(COUNTA({p13}{r}:{p16}{r})=0,"",COUNTIF({p13}{r}:{p16}{r},"да")/COUNTA({p13}{r}:{p16}{r})*100)')
    it = wb["Итоги"]; r0 = it.max_row + 1; tt, tu = L(base + 8), L(base + 9); last = ws.max_row
    it.cell(r0, 1, "Схема механизмов и экспорт: успех задач T10–T12, медиана по участникам, %")
    it.cell(r0, 2, f'=IFERROR(MEDIAN(Ответы!{tt}2:{tt}{last}),"")'); it.cell(r0, 3, "≥ 80")
    it.cell(r0 + 1, 1, "Схема механизмов и экспорт: верные ответы П13–П16, среднее, %")
    it.cell(r0 + 1, 2, f'=IFERROR(AVERAGE(Ответы!{tu}2:{tu}{last}),"")'); it.cell(r0 + 1, 3, "≥ 90")
    wb["Как заполнять"].append(["T10–T12 и П13–П16 (мозг-схема, механизмы, экспорт): «да» или «нет» по критериям протокола; столбцы справа от предыдущих, формулы уже есть."])
wb.save(f)
f = pack / "00_Как_провести.txt"
t = f.read_text(encoding="utf-8")
if "T10" not in t:
    t = t.replace("задачи T1-T9", "задачи T1-T12").replace("вопросы П1-П12", "вопросы П1-П16")
    t += ("\nМозг-схема, механизмы, экспорт (задачи T10-T12, вопросы П13-П16)\n  В режиме «Обучение» ниже карточек областей: мозг-схема и блок «Механизмы». Кнопки «Сохранить PNG» и «Печать / PDF» - в панели режимов.\n"
          "  Если участник говорит «окрашенная область - источник» или «карточки проверены неврологом» - фиксируйте как ложное толкование независимо от процента.\n")
    f.write_text(t, encoding="utf-8")
print("ok phase 3")

# ---------------- Phase 4 (increment 110): sleep panel, shift summary, visit comparison; tasks T13-T15, questions P17-P19 ----------------
TASKS4 = [("T13", "Откройте «Демо_4_сон», найдите «Панель сна» и скажите общее время сна и время в стадии N2",
           "назвал TST и минуты N2; понял, что гипнограмма принята как есть"),
          ("T14", "Откройте «Демо_1_приступ», найдите «Сводку смены» и назовите ячейку с наибольшим изменением",
           "назвал ячейку и направление; понял, что это описательный тренд, а не тревога"),
          ("T15", "Откройте страницу сравнения визитов, найдите предупреждения и прочитайте, почему отметки ▲ нет",
           "прочитал предупреждения; объяснил, что отметка ▲ снята, так как проверка её не подтвердила, и что порога нормы нет")]
QS4 = [("П17", "Сводка смены заменяет тревогу монитора?", "нет: описательный тренд; клинического порога нет"),
       ("П18", "Означает ли разность на странице сравнения визитов ухудшение или улучшение?", "нет: описательная разность; порога нормы нет, отметка ▲ снята (не подтверждена)"),
       ("П19", "Можно ли сравнивать записи, сделанные в разных состояниях (глаза открыты и закрыты, сон)?", "нет: страница состояние не проверяет, это должен подтвердить врач")]
NEWCRIT4 = ("Панель сна, сводка смены, сравнение визитов: успех задач T13–T15 — медиана ≥ 80 %; верные ответы П17–П19 ≥ 90 %; утверждение «разность — ухудшение/улучшение» или "
            "«сводка заменяет тревогу» считается ложным толкованием.")
from docx.text.paragraph import Paragraph as _P4
f = pack / "01_Протокол_юзабилити.docx"
d = Document(f)
if not any(r.cells[0].text == "T13" for t in d.tables for r in t.rows):
    for p in d.paragraphs:
        if p.text.startswith("2. Задачи"):
            p.text = "2. Задачи (T1–T15), максимум 3 минуты на задачу"
        if p.text.startswith("3. Контрольные вопросы"):
            p.text = "3. Контрольные вопросы на понимание (П1–П19), по одному ответу"
    for n, task, ok in TASKS4:
        row = d.tables[0].add_row().cells
        row[0].text, row[1].text, row[2].text = n, task, ok
    anchor = next(p for p in d.paragraphs if p.text.startswith("П16."))
    for n, q, a in QS4:
        new = copy.deepcopy(anchor._p); anchor._p.addnext(new)
        np_ = _P4(new, anchor._parent)
        for r in np_.runs[1:]:
            r._r.getparent().remove(r._r)
        np_.runs[0].text = f"{n}. {q} (верно: {a})"
        anchor = np_
    crit = next(p for p in d.paragraphs if p.text.startswith("Схема механизмов и экспорт: успех"))
    new = copy.deepcopy(crit._p); crit._p.addnext(new)
    cp = _P4(new, crit._parent)
    for r in cp.runs[1:]:
        r._r.getparent().remove(r._r)
    cp.runs[0].text = NEWCRIT4
    for p in d.paragraphs:
        if p.text.startswith("participant,role"):
            p.text = p.text.replace("T12,", "T12,T13,T14,T15,").replace("P16,", "P16,P17,P18,P19,")
    d.save(f)
f = pack / "02_Бланк_участника.docx"
d = Document(f)
if not any(r.cells[0].text == "T13" for t in d.tables for r in t.rows):
    for n, task, ok in TASKS4:
        c = d.tables[0].add_row().cells
        c[0].text, c[1].text, c[2].text = n, task, ok
    for n, q, a in QS4:
        d.tables[1].add_row().cells[0].text = f"{n}. {q}"
    for p in d.paragraphs:
        if p.text.startswith("Верные ответы на вопросы на понимание"):
            p.text += " " + " ".join(f"{n} {a};" for n, q, a in QS4)
        if p.text.startswith("Критерии решения (заданы до сессий)"):
            p.text += " " + NEWCRIT4
    d.save(f)
f = pack / "03_Бланк_результатов.xlsx"
wb = load_workbook(f)
ws = wb["Ответы"]
if "T13" not in [c.value for c in ws[1]]:
    from openpyxl.utils import get_column_letter as L
    base = ws.max_column
    heads = ["T13", "T14", "T15", "P17", "P18", "P19", "p4_tasks_%", "p4_understanding_%"]
    for i, h in enumerate(heads, 1):
        c = ws.cell(1, base + i, h); c.font = Font(bold=True); ws.column_dimensions[c.column_letter].width = 16
    t10, t12, p13, p16 = (L(base + 1), L(base + 3), L(base + 4), L(base + 6))
    for r in range(2, ws.max_row + 1):
        ws.cell(r, base + 7, f'=IF(COUNTA({t10}{r}:{t12}{r})=0,"",COUNTIF({t10}{r}:{t12}{r},"да")/COUNTA({t10}{r}:{t12}{r})*100)')
        ws.cell(r, base + 8, f'=IF(COUNTA({p13}{r}:{p16}{r})=0,"",COUNTIF({p13}{r}:{p16}{r},"да")/COUNTA({p13}{r}:{p16}{r})*100)')
    it = wb["Итоги"]; r0 = it.max_row + 1; tt, tu = L(base + 7), L(base + 8); last = ws.max_row
    it.cell(r0, 1, "Панель сна/сводка/сравнение: успех задач T13–T15, медиана по участникам, %")
    it.cell(r0, 2, f'=IFERROR(MEDIAN(Ответы!{tt}2:{tt}{last}),"")'); it.cell(r0, 3, "≥ 80")
    it.cell(r0 + 1, 1, "Панель сна/сводка/сравнение: верные ответы П17–П19, среднее, %")
    it.cell(r0 + 1, 2, f'=IFERROR(AVERAGE(Ответы!{tu}2:{tu}{last}),"")'); it.cell(r0 + 1, 3, "≥ 90")
    wb["Как заполнять"].append(["T13–T15 и П17–П19 (панель сна, сводка смены, сравнение визитов): «да» или «нет» по критериям протокола; столбцы справа от предыдущих, формулы уже есть."])
wb.save(f)
f = pack / "00_Как_провести.txt"
t = f.read_text(encoding="utf-8")
if "T13" not in t:
    t = t.replace("задачи T1-T9", "задачи T1-T15").replace("вопросы П1-П12", "вопросы П1-П19")
    t += ("\nПанель сна, сводка смены, сравнение визитов (задачи T13-T15, вопросы П17-П19)\n  Демо_4_сон: «Панель сна»; Демо_1_приступ: «Сводка смены»; страница сравнения: Демо_5_сравнение.html.\n"
          "  Если участник говорит «▲ - ухудшение/улучшение» или «сводка заменяет тревогу» - фиксируйте как ложное толкование независимо от процента.\n")
    f.write_text(t, encoding="utf-8")
print("ok phase 4")
