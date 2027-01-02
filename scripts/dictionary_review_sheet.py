"""Word sheets of the case-page texts for review: Russian/Uzbek (default) and Russian/English with the page labels.

    PYTHONPATH=src python scripts/dictionary_review_sheet.py [docs/case_dictionary_review.docx]
    PYTHONPATH=src python scripts/dictionary_review_sheet.py --lang en [docs/case_dictionary_review_en.docx]

Corrections are written into the last column and moved to the configs by hand."""
import argparse
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurolens.outputs.case_dictionary import load_bedside, load_centers, load_dictionary, load_risk, load_ui, load_zones  # noqa: E402
from neurolens.layer5_reasoning.rules_engine import CAVEATS  # noqa: E402

FIELDS = (("title", "Название"), ("plain", "Простыми словами"), ("not_means", "Чего это не значит"),
          ("ask_neurologist", "Что уточнить неврологу"), ("term", "Термин"), ("principle", "Принцип"))
RELIABILITY = {"checked": "проверено", "partial": "проверено частично", "not_checked": "не проверено", "failed": "проверку не прошло"}
QUESTIONS = ("Отметки острых разрядов (детектор проверку не прошёл) и непериодические отметки с уверенностью ниже 0,5 не "
             "подтверждают симптом, а дают только «слабое совпадение». Согласны?",
             "Поиск приступов на рутинной ЭЭГ помечен «не проверено» (проверяли только на длительных записях). Согласны?",
             "Страница показывает выводы только для взрослой (от 18 лет) рутинной ЭЭГ. Согласны?",
             "Сопоставление пробы с отметкой ЭЭГ включено только для зрения: для движений и слуха связь на здоровых людях не подтвердилась, остальные центры не проверялись. Согласны?",
             "В заключении встречается «латерализованный структурный/раздражительный процесс» (о ритмических медленных волнах с одной стороны). Понятно ли это неврологу? Может быть, лучше «ирритативный» или другое слово?",
             "Раздел со слабыми и непроверенными отметками называется «Места, которые стоит посмотреть». Не слишком ли это убедительно? Как назвали бы вы?",
             "Когда молчат 8–11 датчиков из 19, программа их в расчёт не берёт, даёт вывод с предупреждением и просит повторить запись. Или вывода лучше не давать совсем? С какого числа молчащих датчиков?",
             "Ребёнку до 18 лет страница вывода не показывает, а протокол даёт черновик с оговоркой. Оставить черновик или убрать его и там?",
             "Какой находки или важного предупреждения здесь не хватает?")


def table(doc, rows, widths, whole=True):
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
    for row in t.rows[:-1] if whole else t.rows[:1]:  # one table stays on one page, unless it is longer than a page
        for c in row.cells:
            c.paragraphs[0].paragraph_format.keep_with_next = True
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    head = OxmlElement("w:tblHeader")               # repeat the header row on every page
    head.set(qn("w:val"), "true")
    t.rows[0]._tr.get_or_add_trPr().append(head)
    return t


EN_FIELDS = {"title": "Title", "plain": "In plain words", "not_means": "What this does not mean",
             "ask_neurologist": "What the neurologist should clarify", "term": "Term", "principle": "Principle"}
EN_QUESTIONS = ("Sharp discharge marks (the detector did not pass the check) and non-periodic marks with confidence below 0.5 do not "
                "support a symptom; they give only a “weak match”. Do you agree?",
                "The seizure search on routine EEG is labelled “not checked” (it was checked only on long-term recordings). Do you agree?",
                "The page shows conclusions only for routine EEG in adults (18 years and older). Do you agree?",
                "A bedside check is compared with an EEG mark only for vision: for movement and hearing the link was not confirmed in "
                "healthy people, and the other centers were not checked. Do you agree?",
                "The conclusion may say “lateralized structural/irritative process” (about rhythmic slow waves on one side). Is this clear to a neurologist? Would another word be better?",
                "The section with weak and unchecked marks is called “Places worth a look”. Does it sound too convincing? What would you call it?",
                "When 8 to 11 of the 19 electrodes are silent, the program leaves them out, gives a conclusion with a warning and asks to repeat the recording. "
                "Would it be better to give no conclusion at all? From how many silent electrodes?",
                "For a child under 18 the page shows no conclusion, while the protocol gives a draft with a caveat. Should the draft stay or be removed there too?",
                "Which finding or important warning is missing here?",
                "Does the English sound more certain than it should anywhere, even if the translation is accurate?")


def alarm_samples():
    """One example of every critical warning, made by the program itself, so the sheet cannot drift from the page."""
    from neurolens.contracts.events import AcnsModifiers, DetectionResult, Event, Localization, SeizureBurden
    from neurolens.critical.safety import scan_critical_findings, scan_review_findings

    def ev(code, group, seconds, **kw):
        return Event(code=code, label_ru=code, label_uz=code, group=group, t_start=0.0, t_end=float(seconds), confidence=0.7, **kw)

    cases = [
        DetectionResult(events=[ev("ictal_rhythm", "ictal", 40), ev("burst_suppression", "suppression", 60),
                                ev("lpds", "periodic", 60, acns=AcnsModifiers(frequency_hz=2.0, plus_features=["+F"], iic=True))]),
        DetectionResult(events=[ev("ictal_rhythm", "ictal", 900)]),
        DetectionResult(events=[ev("ictal_ml", "ictal", 900, metadata={"status_intervals": []})]),
        DetectionResult(events=[ev("ictal_ml", "ictal", 40, metadata={"review_candidate": "routine_eeg_unvalidated"})]),
        *(DetectionResult(events=[ev("lpds", "periodic", 60, acns=AcnsModifiers(frequency_hz=1.2, iic=True),
                                     metadata={"periodic_doubt": d, "longest_run_s": 3.0})]) for d in ("heartbeat", "brief")),
        *(DetectionResult(events=[ev("lpds", "periodic", 60, acns=AcnsModifiers(frequency_hz=2.0, iic=True), localization=Localization(lateralization="left"),
                                     metadata={"detector": "repeating_shape", **m})]) for m in ({}, {"periodic_doubt": "unsure"}, {"periodic_doubt": "no_ecg"})),
        DetectionResult(events=[ev("ictal_rhythm", "ictal", 40)],
                        seizure_burden=SeizureBurden(n_seizures=3, seizure_fraction=0.2, seizures_per_hour=9.0)),
    ]
    found = {}
    for d in cases:
        for f in scan_critical_findings(d) + scan_review_findings(d, 0.8):
            found.setdefault((f.code, f.text.ru) if f.code == "periodic_review" else f.code, f)
    return list(found.values())


def conclusion_samples():
    """Every form of the conclusion, made by the same code as on the page (the numbers are examples)."""
    from types import SimpleNamespace

    from neurolens.layer4_detect.base import LABELS, LABELS_EN
    from neurolens.layer5_reasoning.record_model import _label, _label_en
    from neurolens.layer6_interpret.deterministic_provider import impression_text
    from neurolens.pipeline.config_loader import load_configs
    from neurolens.pipeline.pipeline import _impression_with_validation, apply_record_score

    icfg = load_configs().impression.model_copy(update={"record_model_decides": True})

    def node(code, physiology):
        return {"physiology": physiology, "kind": "event", "label_ru": LABELS[code][0], "label_uz": LABELS[code][1], "label_en": LABELS_EN[code]}

    clean, unsure, bad = impression_text([]), impression_text([node("spike", "uncertain")]), impression_text([node("focal_slowing", "pathologic")])
    out = [clean, unsure, bad]
    why = [{"label_ru": _label("pdr_hz")[0], "label_uz": _label("pdr_hz")[1], "label_en": _label_en("pdr_hz")}]
    kept = sorted(icfg.record_model_cannot_clear)
    for imp, p, abnormal, nodes in ((clean, 0.99, False, []), (bad, 0.01, True, []), (clean, icfg.threshold_for(40) + 0.001, False, []),
                                    (impression_text([node("burst_suppression", "pathologic")]), 0.01, True, kept)):
        rep = SimpleNamespace(impression=imp)
        apply_record_score(rep, {"age_years": 40, "impression_abnormal": abnormal, "pathologic_nodes": nodes}, p, icfg, why)
        out.append(rep.impression)
    for decided in (True, False):                    # the note on how well such conclusions were checked
        x = _impression_with_validation(clean, icfg, decided)
        out.append(SimpleNamespace(ru=x.ru[len(clean.ru):].strip(), en=x.en[len(clean.en):].strip()))
    return out


def model_samples():
    """Names of findings and what the program says may lie behind them."""
    from neurolens.layer4_detect.base import LABELS, LABELS_EN
    from neurolens.pipeline.config_loader import load_configs

    adult = [r for r in load_configs().rule_base.chains if not r.id.startswith("neonatal")]
    return ([(c, LABELS[c][0], LABELS_EN[c]) for c in LABELS if not c.startswith("neonatal")],
            [(r.id, " ".join(r.effect_ru.split()), r.effect_en) for r in adult])


def risk_rows():
    """Texts of the seizure risk block: (where, text in all languages)."""
    r = load_risk()
    return ([x for i in r["items"] for x in ((f"{i['id']}", i["name"]), (f"{i['id']}, {i['points']}", i["what"]))]
            + [(f"{n}", x["risk"]) for n, x in enumerate(r["table"])] + [(f">= {p['from']}", p["level"]) for p in r["plan"]] + list(r["text"].items()))


def warning_samples():
    """Warnings about the recording itself (increments 220-223): (when shown, text in all languages)."""
    from neurolens.outputs.case_model import TEXT, electrode_note

    left = ["Fp1", "F7", "F3", "T3", "C3", "T5", "P3", "O1"]
    return [("2", electrode_note({"silent": left[2:5:2], "unreliable": 0})), ("8–11", electrode_note({"silent": left, "unreliable": 0, "left_out": True}))] + [
        (k, TEXT[k]) for k in ("no_signal", "nothing_urgent", "montage", "montage_sedated", "pops", "child_page", "child_protocol", "not_searched", "nothing_urgent_weak", "half_L", "focal", "review_now")]


WHEN = {"2": "Молчат два датчика", "8–11": "Молчат 8–11 датчиков", "no_signal": "Сигнала нет совсем", "nothing_urgent": "Срочных отметок нет", "montage": "Похоже, перепутаны подписи",
        "montage_sedated": "То же под седацией", "pops": "Щелчки контакта", "child_page": "Младше 18 лет, страница", "child_protocol": "Младше 18 лет, протокол", "not_searched": "Датчиков слишком мало",
        "nothing_urgent_weak": "Срочного нет, но запись плохая", "half_L": "Молчит вся левая половина", "focal": "Жалоба похожа на инсульт", "review_now": "Есть места, похожие на приступ"}


def page(doc):
    s = doc.sections[0]
    s.orientation, s.page_width, s.page_height = WD_ORIENT.LANDSCAPE, Mm(297), Mm(210)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(18)
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.styles["Normal"].font.name = "Arial"


def build_en(path):
    """The English sheet: headings in English for a reader without Russian; Russian stays as the original."""
    from neurolens.outputs.case_model import TEXT

    rel = {k: v["en"] for k, v in load_ui()["rl"].items()}
    doc = Document()
    page(doc)

    def rows(items, first="Field"):
        table(doc, [(first, "Russian (original)", "English", "Correction")] + [(k, x["ru"], x["en"], "") for k, x in items], (34, 80, 80, 67), whole=len(items) <= 8)
        doc.add_paragraph()

    doc.add_heading("Review of the “Case page” texts: English", 0)
    doc.add_paragraph("These texts are read by a neurologist without EEG training. Neither the content nor the English translation has been reviewed by a doctor yet.")
    doc.add_paragraph("How to fill in: if the English text is right, leave “Correction” empty. If not, write the full new text. The main rule: "
                      "plain words must not sound more certain than the data allow. The Russian column is the original; you do not need to read it.")
    doc.add_paragraph("Reviewed by: ______________________    Date: ____________")
    doc.add_heading("Questions for the doctor", 1)
    table(doc, [("Question", "Answer")] + [(q, "") for q in EN_QUESTIONS], (150, 111))
    doc.add_heading("Bedside checks", 1)
    doc.add_paragraph("We wrote these checks ourselves; no licensed scales were used. The version for the left zone is shown (the right side of the body "
                      "is tested); for the right zone the side changes to left. Please check the instruction, the normal result and the zone.")
    zones = load_zones()["zones"]
    for b in load_bedside()["tests"]:
        side = {"ru": "правой", "en": "right"}
        rows([(k, {g: b[f][g].replace("{opp}", side[g]) for g in side}) for f, k in (("name", "Check"), ("do", "What to do"), ("normal", "Normal"))]
             + [("Zones", {g: ", ".join(zones[z]["name"][g] for z in b["zones"]) for g in side})])
    doc.add_heading("Cortical centers", 1)
    for c in load_centers()["centers"].values():
        rows([("Name", c["name"]), ("What it does", c["does"])] + ([("Note", c["note"])] if c["note"] else [])
             + ([("Check of the link with EEG", c["evidence"]["result"])] if c["evidence"] else []))
    doc.add_heading("Head zones (findings map)", 1)
    rows([x for z in zones.values() for x in (("Name", z["name"]), ("What it does", z["does"]))])
    doc.add_heading("Seizure risk block (2HELPS2B score)", 1)
    doc.add_paragraph("The points and risks are from the published papers (Struck 2017 and 2020); the wording is ours. Please check that the short "
                      "definitions are right and that the result does not sound like a prognosis or an order.")
    rows(risk_rows(), "Place")
    doc.add_heading("Explanations of EEG findings", 1)
    for n, (code, e) in enumerate(load_dictionary()["entries"].items(), 1):
        doc.add_heading(f"{n}. {e['title']['en']}  ({code})", 2)
        doc.add_paragraph(f"Reliability shown on the page: {rel[e['reliability']]}.   ☐ agree   ☐ change: ____________").paragraph_format.keep_with_next = True
        rows([(label, e[k]) for k, label in EN_FIELDS.items()])
    doc.add_heading("Critical warnings and the “review” mark (the numbers are examples)", 1)
    rows([(f.code, {"ru": f.text.ru, "en": f.text.en}) for f in alarm_samples()], "Code")
    doc.add_heading("Warnings about the recording (the electrode names are examples)", 1)
    rows(warning_samples(), "When")
    doc.add_heading("Conclusion (the numbers are examples)", 1)
    rows([(str(i), {"ru": x.ru, "en": x.en}) for i, x in enumerate(conclusion_samples(), 1)], "No.")
    names, effects = model_samples()
    doc.add_heading("Names used in the conclusion", 1)
    rows([(c, {"ru": ru, "en": en}) for c, ru, en in names], "Code")
    doc.add_heading("Possible causes named in the conclusion", 1)
    rows([(c, {"ru": ru, "en": en}) for c, ru, en in effects], "Code")
    doc.add_heading("Caveats added to burst suppression in the conclusion", 1)
    rows([("Sedatives and temperature not given", CAVEATS["unknown"]), ("Sedatives given, or temperature below 34 °C", CAVEATS["reversible"])], "When")
    doc.add_heading("Page labels: headings, buttons, legends", 1)
    labels = [(k if not j else f"{k}.{j}", x) for k, v in load_ui().items() for j, x in ((("", v),) if "ru" in v else v.items())]
    rows(labels + list(TEXT.items()), "Code")
    doc.save(path)


def build(path):
    d = load_dictionary()
    doc = Document()
    page(doc)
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
    doc.add_heading("Риск приступов (шкала 2HELPS2B)", 1)
    doc.add_paragraph("Баллы и риски взяты из опубликованных работ (Struck 2017 и 2020), слова наши. Проверьте, верны ли короткие определения и не звучит "
                      "ли итог как прогноз или назначение.")
    table(doc, [("Место", "Русский", "O‘zbekcha", "Правка")] + [(k, x["ru"], x["uz"], "") for k, x in risk_rows()], (34, 80, 80, 67), whole=False)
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
    doc.add_heading("Оговорки в заключении", 1)
    doc.add_paragraph("Программа добавляет одну из этих фраз к находке «вспышка-подавление», в зависимости от того, что известно о седации и температуре.").paragraph_format.keep_with_next = True
    table(doc, [("Когда", "Русский", "O‘zbekcha", "Правка")]
          + [(when, CAVEATS[k]["ru"], CAVEATS[k]["uz"], "") for k, when in (("unknown", "Седативы и температура не указаны"),
                                                                             ("reversible", "Указаны седативы или температура ниже 34 °C"))], (34, 80, 80, 67))
    doc.add_heading("Предупреждения о записи", 1)
    doc.add_paragraph("Эти фразы стоят рядом с выводом. Проверьте, понятно ли, что делать, и не успокаивают ли они зря. Названия датчиков даны для примера.")
    table(doc, [("Когда", "Русский", "O‘zbekcha", "Правка")] + [(WHEN[k], x["ru"], x["uz"], "") for k, x in warning_samples()], (34, 80, 80, 67), whole=False)
    doc.add_heading("Вопросы к врачу", 1)
    table(doc, [("Вопрос", "Ответ")] + [(q, "") for q in QUESTIONS], (150, 111))
    doc.save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--lang", choices=("uz", "en"), default="uz")
    a = ap.parse_args()
    if a.lang == "en":
        build_en(a.path or "docs/case_dictionary_review_en.docx")
    else:
        build(a.path or "docs/case_dictionary_review.docx")
