"""Increment 237: one short first sheet of the PDF with the warnings whole and the conclusion (docs/increment237_protocol.md)."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hunt_false_calm_case as h  # noqa: E402

from neurolens.contracts.events import DetectionResult  # noqa: E402
from neurolens.contracts.report import Bilingual, Confidence, CriticalFinding, LLMReport, ReportSection  # noqa: E402
from neurolens.contracts.signal import PatientInfo, UnifiedSignal  # noqa: E402
from neurolens.outputs import pdf_report  # noqa: E402
from neurolens.outputs.case_model import lead_notes  # noqa: E402

@pytest.fixture(autouse=True)
def read_once(monkeypatch):
    """The dictionaries are read from disk once, not for each of the 595 states."""
    from functools import lru_cache

    from neurolens.outputs import case_dictionary as d

    for name in ("load_dictionary", "ui_texts"):
        monkeypatch.setattr(d, name, lru_cache(getattr(d, name)))


BASIS = {"ru": " (Разделение «норма/отклонения» проверено на 233 записях.)", "uz": " («Norma/og‘ish» ajratilishi 233 yozuvda tekshirilgan.)"}


def made_report(made, lead, extra=""):
    said = lead["state"][::-1] if lead["state"] else []
    why = {g: " ".join([*(n[g] for n in said), extra]).strip() for g in ("ru", "uz")}
    imp = made["report"]["impression"]
    return LLMReport(mode="A", impression=Bilingual(ru=imp["ru"] + BASIS["ru"], uz=imp["uz"] + BASIS["uz"]), overall_confidence=Confidence(value=.5, label_ru="средняя", label_uz="x"),
                     escalation_reason=Bilingual(**why) if why["ru"] else None, critical_findings=[CriticalFinding(**c) for c in made["critical_findings"]],
                     review_findings=[CriticalFinding(**c) for c in made["review_findings"]], sections=[ReportSection(key="background", text=Bilingual(ru="Фон ровный.", uz="Fon tekis."))], reasoning_trace=["шаг первый"])


SIG = UnifiedSignal(signal=np.zeros((2, 256), dtype=np.float32), sampling_rate_hz=256, channel_names=["C3", "C4"], patient=PatientInfo(age_years=40))


@pytest.fixture
def said(monkeypatch):
    out, real = [], pdf_report.Paragraph
    monkeypatch.setattr(pdf_report, "Paragraph", lambda text, *a, **k: out.append(re.sub(r"<[^>]+>", "", text)) or real(text, *a, **k))
    return out


def printed(said):
    """Where the printed sheet begins: the same sheet is laid out once before, to measure it."""
    return len(said) - 1 - said[::-1].index("Протокол ЭЭГ — NeuroLens")


def states(configs):
    for code, conf, made in h.marks():
        for name, (ch, _) in {"чистая": ({}, None), **h.SPOILED}.items():
            r = h.result(made, ch)
            r["recording"]["context"]["symptoms"] = ["слабость правой руки"]           # the longest sheet: the stroke warning too
            yield code, name, made, lead_notes(r, configs.thresholds)


def test_the_first_sheet_is_one_page_in_every_state(configs):
    long = []
    for code, name, made, lead in states(configs):
        n = pdf_report.first_sheet_pages(made_report(made, lead), SIG, lead)
        if n != 1:
            long.append((code, name, n))
    assert not long, (len(long), long[:5])


def test_nothing_is_shortened_or_lost(configs, said, tmp_path):
    for i, (code, name, made, lead) in enumerate(states(configs)):
        if i % 23:
            continue
        said.clear()
        r = made_report(made, lead, "Особое замечание.")
        pdf_report.build_pdf_report(r, DetectionResult(), SIG, "double_banana", {}, tmp_path / "r.pdf", lead=lead)
        cut = said.index(pdf_report.DETAILS)
        start = printed(said)
        first, rest = "\n".join(said[start:cut]), "\n".join(said[cut:])
        whole = [n["ru"] for k in ("first", "state", "side", "review", "calm") for n in lead[k]] + [c.text.ru for c in [*r.critical_findings, *r.review_findings]] + [made["report"]["impression"]["ru"], "Особое замечание."]
        for w in whole:
            assert w in first, (code, name, w[:60])
        for w in ("Фон ровный.", "233 записях", "шаг первый"):
            assert w in rest
        every = first + rest
        for n in lead["state"]:
            assert n["uz"] in every and first.count(n["ru"]) == (2 if n in lead["half"] else 1)


def test_the_order_of_the_sheet(configs, said, tmp_path):
    made = next(m for _, _, m in h.marks())
    r = h.result(made, {"silent": h.LEFT})
    r["recording"]["context"]["symptoms"] = ["слабость правой руки"]
    lead = lead_notes(r, configs.thresholds)
    pdf_report.build_pdf_report(made_report(made, lead), DetectionResult(), SIG, "double_banana", {}, tmp_path / "r.pdf", lead=lead)
    t = "\n".join(said[printed(said):])
    at = [t.index(x) for x in ("не исключает инсульт", "Левая половина", "не меньше половины записи молчали", "Срочных отметок нет", "паттернов не выделено", "Проверено только деление", pdf_report.DETAILS, "Фон ровный.")]
    assert at == sorted(at)


def test_a_withheld_conclusion_is_said_once(said, tmp_path):
    no = Bilingual(ru="Заключение не выведено: запись короткая.", uz="Xulosa chiqarilmadi: yozuv qisqa.")
    r = LLMReport(mode="A", impression=no, escalation_reason=Bilingual(ru=no.ru + " Было 2 перерыва.", uz=no.uz + " 2 tanaffus."), overall_confidence=Confidence(value=0, label_ru="низкая", label_uz="past"))
    pdf_report.build_pdf_report(r, DetectionResult(), SIG, "double_banana", {}, tmp_path / "r.pdf")
    t = "\n".join(said[printed(said):])
    assert t.count(no.ru) == 1 and t.count("Было 2 перерыва.") == 1 and "Проверено только" not in t


def test_drugs_and_the_question_are_not_cut(said):
    from neurolens.contracts.signal import ClinicalContext

    drugs, asks = ["levetiracetam 1000 mg", "valproate 900 mg", "lacosamide 200 mg", "clobazam 10 mg"], "Повторные эпизоды потери сознания в течение месяца, исключить бессудорожный статус; была травма головы"
    sig = SIG.model_copy(update={"context": ClinicalContext(sedatives=drugs, antiseizure_meds=drugs, clinical_question=asks)})
    r = LLMReport(mode="A", impression=Bilingual(ru="Заключение: x", uz="Xulosa: x"), overall_confidence=Confidence(value=0, label_ru="н", label_uz="p"))
    assert pdf_report.first_sheet_pages(r, sig) == 1
    t = "\n".join(said[printed(said):])
    assert t.count(", ".join(drugs)) == 2 and asks in t


def test_everything_bad_at_once_still_fits(configs, said, tmp_path):
    """Then the Uzbek of the warnings moves to the second sheet, and the first says so; the Russian stays whole."""
    bad = {"silent": h.LEFT, "sedatives": ["propofol"], "swapped": True, "artefact": .8, "loud": 8.0, "flags": ["band_cut:slow_weak", "electrode_pop:F3"]}
    moved = 0
    for code, conf, made in h.marks():
        r = h.result(made, bad)
        r["recording"]["context"]["symptoms"] = ["слабость правой руки"]
        lead = lead_notes(r, configs.thresholds)
        rep = made_report(made, lead)
        assert pdf_report.first_sheet_pages(rep, SIG, lead) == 1, code
        said.clear()
        if conf > .5:
            pdf_report.build_pdf_report(rep, DetectionResult(), SIG, "double_banana", {}, tmp_path / "r.pdf", lead=lead)
            cut = len(said) - 1 - said[::-1].index(pdf_report.DETAILS)
            last = "\n".join(said[:cut][-60:])
            assert all(n["ru"] in last for n in lead["state"]) and all(any(n["uz"] in x for x in said) for n in lead["state"])
            moved += any(pdf_report.UZ_NEXT in x for x in said[:cut])
    assert moved


def test_complaint_card_number_and_signature(said):
    """Increment 238. The complaint is whole; the card number and the signature are written by hand."""
    from neurolens.contracts.signal import ClinicalContext

    told = ["слабость правой руки", "нарушение речи <2 часов"]
    r = LLMReport(mode="A", impression=Bilingual(ru="Заключение: x", uz="Xulosa: x"), overall_confidence=Confidence(value=0, label_ru="н", label_uz="p"))
    assert pdf_report.first_sheet_pages(r, SIG.model_copy(update={"context": ClinicalContext(symptoms=told)})) == 1
    t = "\n".join(said)
    assert "слабость правой руки; нарушение речи &lt;2 часов" in t
    assert t.index("Код или номер карты: ___") < t.index("Жалоба") < t.index("Заключение: x") < t.index("Запись просмотрел врач: ___") < t.index("Подпись: ___")
    said.clear()
    pdf_report.first_sheet_pages(r, SIG)
    assert "не указана" in "\n".join(said)
