"""Builds the neurologist review pack (xlsx + short docx instruction) from the live YAML, so it never drifts from the product.

    PYTHONPATH=src python scripts/make_review_sheet.py docs/review_pack
"""
import sys
from pathlib import Path

import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
atlas = yaml.safe_load((ROOT / "configs/atlas/state_region_age_v1.yaml").read_text(encoding="utf-8"))["entries"]
kb = yaml.safe_load((ROOT / "configs/rules/symptom_region_map_v1.yaml").read_text(encoding="utf-8"))["entries"]
age = yaml.safe_load((ROOT / "configs/norms/age_norms.yaml").read_text(encoding="utf-8"))
REG = {"frontal": "лобная", "central": "центральная", "temporal": "височная", "parietal": "теменная", "occipital": "затылочная", "all": "все"}
LAT = {"contralateral": "контралатерально стороне симптома", "dominant": "доминантное полушарие (по руке)", "nondominant": "недоминантное полушарие", "none": "без латерализации"}
VERD = ["Согласен", "Изменить", "Убрать", "Не знаю"]
HDR = PatternFill("solid", fgColor="D9E2F3"); WRAP = Alignment(wrap_text=True, vertical="top")


def sheet(wb, title, headers, rows, widths):
    ws = wb.create_sheet(title)
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True); c.fill = HDR; c.alignment = WRAP
    for r in rows:
        ws.append(r)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP
    ws.freeze_panes = "A2"
    return ws


def verdict_col(ws, col, n):
    dv = DataValidation(type="list", formula1='"' + ",".join(VERD) + '"', allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"{col}2:{col}{n + 1}")


wb = Workbook(); wb.remove(wb.active)
ws = wb.create_sheet("Инструкция")
for line in ["Лист ревизии знаний NeuroLens (состояние × область × возраст; симптом ↔ область).",
             "Цель: невролог/нейрофизиолог проверяет, что справочник верен, прежде чем он используется в клинике. Сейчас все строки — «не ревизовано».",
             "Как заполнять: на листах «Атлас», «Карточки областей», «Симптом-область», «Возрастные ЗДР», «Механизмы» и «Формулировки» выберите в колонке «Вердикт» один из: Согласен / Изменить / Убрать / Не знаю.",
             "Если «Изменить» — запишите правку в «Предлагаемая правка» и (по возможности) источник в «Источник». Если «Убрать» — коротко причину в «Комментарий».",
             "Что НЕ нужно оценивать: качество кода и числа точности (они проверяются отдельно по данным).",
             "Что особенно важно: (1) латерализация и доминантность; (2) числа (Гц, возраст); (3) «ловушки» — не пропущена ли важная норма/вариант; (4) чего не хватает (лист «Чего не хватает»).",
             "После заполнения верните файл: правки переносятся в версию 2 справочника, изменения фиксируются в журнале (DECISIONS.md).",
             "Ограничения: все положения — учебниковый уровень; первоисточники инженерами не проверялись. Продукт — поддержка врача, не диагноз."]:
    ws.append([line])
ws.column_dimensions["A"].width = 140
for r in ws.iter_rows():
    r[0].alignment = WRAP

from neurolens.layer5_reasoning.atlas import STATES_RU


def _age(e):
    if "pma_min" in e:
        return f"PMA {e['pma_min']}–{e['pma_max']} нед"
    return f"{e['age_min']:g}+ лет" if e["age_max"] >= 150 else f"{e['age_min']:g}–{e['age_max']:g} лет"


rows = [[e["id"], STATES_RU.get(e["state"], e["state"]), _age(e),
         REG.get(e["region"], e["region"]), e["expect_ru"], e["pitfall_ru"], "проверяется в записи" if e.get("checkable") else "справочно", "", "", "", ""] for e in atlas]
ws = sheet(wb, "Атлас", ["ID", "Состояние", "Возраст", "Область", "Что ожидается", "Ловушка / нормальный вариант", "Использование", "Вердикт", "Предлагаемая правка", "Источник", "Комментарий"], rows, [18, 11, 14, 13, 60, 50, 16, 12, 40, 25, 30])
verdict_col(ws, "H", len(rows))

rows = [[k["id"], k["name_ru"], ", ".join(REG[r] for r in k.get("regions", [])) or "диффузно", LAT.get(k.get("lateral", "none"), "диффузное замедление" if k.get("diffuse") else ""),
         "; ".join(k["stems"]), "", "", "", ""] for k in kb]
ws = sheet(wb, "Симптом-область", ["ID", "Синдром", "Ожидаемые области", "Латерализация", "Ключевые основы слов (распознавание)", "Вердикт", "Предлагаемая правка", "Источник", "Комментарий"], rows, [22, 40, 28, 34, 50, 12, 40, 25, 30])
verdict_col(ws, "F", len(rows))

cards = yaml.safe_load((ROOT / "configs/atlas/region_cards_v1.yaml").read_text(encoding="utf-8"))
allc = dict(cards["regions"]); allc["diffuse"] = cards["diffuse"]
rows = [[k, c["name_ru"], c["function_ru"], c["normal_ru"], c["shifts_ru"], c["traps_ru"], "", "", "", ""] for k, c in allc.items()]
ws = sheet(wb, "Карточки областей", ["ID", "Область", "Функция", "Норма", "Что читать", "Ловушки", "Вердикт", "Предлагаемая правка", "Источник", "Комментарий"], rows, [12, 24, 45, 45, 45, 45, 12, 40, 25, 30])
verdict_col(ws, "G", len(rows))

rows = []
for name in ("adult", "child_school", "child_early", "toddler", "infant"):
    b = age[name]; rng = b["posterior_dominant_rhythm_hz"]
    rows.append([name, f"{b.get('min_age_years', 0):g}–{b.get('max_age_years', '∞')}", f"{rng[0]:g}–{rng[1]:g} Гц", b.get("expected_background", ""), ", ".join(b.get("physiologic_variants", [])), "", "", "", ""])
ws = sheet(wb, "Возрастные ЗДР", ["Группа", "Возраст, лет", "Диапазон ЗДР", "Ожидаемый фон", "Нормальные варианты в базе", "Вердикт", "Предлагаемая правка", "Источник", "Комментарий"], rows, [16, 14, 16, 22, 40, 12, 40, 25, 30])
verdict_col(ws, "F", len(rows))

steps = [("Шаг 0", "Качество и монтаж: референт, число электродов, отбраковка, проверка меток"), ("Шаг 1", "Контекст: возраст/PMA, рука, препараты, симптомы, пробы"),
         ("Шаг 2", "Состояние определяет врач; автоматический индикатор дремоты не подтверждён"), ("Шаг 3", "Фон против ожидаемого (возраст × состояние), одиночный выход асимметрии за коридор = «наблюдение»"),
         ("Шаг 4", "События с областью/полушарием; сторона очага по фоновой мощности не утверждается"), ("Шаг 5", "Дерево типов находок (диффузное/фокальное замедление/асимметрия/эпилептиформные/ритмические)"),
         ("Шаг 6", "Клиника ↔ ЭЭГ: вердикты подтверждает/слабо/противоречит/сторона не указана/нет коррелята"), ("Шаг 7", "Формулировки: «нет коррелята ≠ нет патологии», без заявлений об источнике")]
rows = [[a, b, "", "", ""] for a, b in steps]
ws = sheet(wb, "Формулировки", ["Шаг алгоритма", "Положение", "Вердикт", "Предлагаемая правка", "Комментарий"], rows, [14, 90, 12, 40, 30])
verdict_col(ws, "C", len(rows))


mech = yaml.safe_load((ROOT / "configs/atlas/mechanism_cards_v1.yaml").read_text(encoding="utf-8"))
mech = mech["cards"]
EVID = {"confirmed_by_us": "подтверждено нами", "textbook": "учебник", "not_established": "не установлено"}
rows = [[m["id"], m["title_ru"], EVID.get(m["evidence"], m["evidence"]), m["tldr_ru"], m["mechanism_ru"], m["see_ru"], m["not_ru"], m["ours_ru"], "", "", "", ""] for m in mech]
ws = sheet(wb, "Механизмы", ["ID", "Явление", "Метка доказательности", "Кратко", "Механизм", "Что видно на странице", "Чего НЕ означает", "Наши данные", "Вердикт", "Предлагаемая правка", "Источник", "Комментарий"], rows, [22, 30, 18, 40, 60, 40, 40, 45, 12, 40, 25, 30])
verdict_col(ws, "I", len(rows))

rows = [[i + 1, t, "", ""] for i, t in enumerate(["Какие важные нормальные варианты не в базе?", "Какие синдромы/симптомы стоит добавить (например, афазии по типам, акалькулия, апраксия)?",
                                                   "Верно ли допущение «речь доминантна как рука» для вашей популяции?", "Какие возрастные нормы вы считаете неточными (в т.ч. пожилые, подростки)?",
                                                   "Какие формулировки в выводе опасны или вводят в заблуждение?"])]
sheet(wb, "Чего не хватает", ["№", "Вопрос", "Ответ", "Источник"], rows, [5, 90, 70, 25])
wb.save(out / "review_sheet_atlas_symptoms.xlsx")

from docx import Document
d = Document(); d.add_heading("Ревизия знаний NeuroLens: что проверить", 1)
for t in ["Файл review_sheet_atlas_symptoms.xlsx содержит строки справочника, которые продукт использует для сравнения записи с ожиданием и для сопоставления симптомов с ЭЭГ.",
          f"Атлас: {len(atlas)} строк; симптомы-области: {len(kb)} синдромов; карточки областей: {len(allc)} (учебный режим); возрастные ЗДР: 5 групп; шаги алгоритма: {len(steps)}; открытые вопросы: 5; карточки механизмов: {len(mech)} (проверьте и метки «подтверждено нами / учебник / не установлено»).",
          "В колонке «Вердикт» выберите Согласен / Изменить / Убрать / Не знаю. Время: ~45–60 минут.",
          "Особенно просим проверить латерализацию (контралатерально / доминантное), числа (Гц, возраст) и «ловушки».",
          "Статус: все строки не ревизованы; клиническая валидность не проверена; инструмент — поддержка врача."]:
    d.add_paragraph(t)
d.save(out / "review_instructions.docx")
print(len(atlas), len(kb))
