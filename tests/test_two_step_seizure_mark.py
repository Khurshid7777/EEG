"""Increment 154 (D204): on routine EEG a seizure candidate is red from the configured probability and yellow below it."""
import re

import pytest

from neurolens.contracts.events import DetectionResult, Event, EventEvidence
from neurolens.critical.safety import scan_critical_findings, scan_review_findings


def cand(p, t0, dur=40, routine=True):
    return Event(code="ictal_ml", label_ru="x", label_uz="x", group="ictal", t_start=t0, t_end=t0 + dur, confidence=0.9,
                 evidence=[EventEvidence(feature="ml_probability", value=p)] if p is not None else [],
                 metadata={"review_candidate": "routine_eeg_unvalidated"} if routine else {})


def both(events, thr=0.8):
    d = DetectionResult(events=events)
    return [f.code for f in scan_critical_findings(d, candidate_min_probability=thr)], [f.code for f in scan_review_findings(d, thr)]


def test_every_candidate_is_either_red_or_yellow():
    assert both([cand(0.8, 0)]) == (["seizure_candidate"], [])                       # the threshold itself is red
    assert both([cand(0.79, 0)]) == ([], ["seizure_review"])
    assert both([cand(0.31, 0)]) == ([], ["seizure_review"])                         # the weakest is still shown
    assert both([cand(0.9, 0), cand(0.4, 100)]) == (["seizure_candidate"], ["seizure_review"])
    assert both([]) == ([], [])
    assert both([cand(0.4, 0)], thr=None) == (["seizure_candidate"], [])             # no threshold: everything is red, as before


def test_long_term_monitoring_is_not_softened():
    assert both([cand(0.4, 0, routine=False)]) == (["ongoing_seizure"], [])


def test_the_yellow_note_starts_with_the_most_probable_places():
    d = DetectionResult(events=[cand(0.40, 10), cand(0.75, 725), cand(0.60, 200), cand(0.55, 300), cand(0.52, 400), cand(0.51, 500), cand(0.95, 900)])
    text = scan_review_findings(d, 0.8)[0].text
    assert re.findall(r"\d+:\d\d", text.ru) == ["12:05", "3:20", "5:00", "6:40", "8:20"]      # five places, the red one is not repeated
    assert "(6)" in text.ru and "не значит" in text.ru
    for other in (text.uz, text.en):
        assert re.findall(r"\d+", other) == re.findall(r"\d+", text.ru)
    red = scan_critical_findings(d, candidate_min_probability=0.8)[0].text
    assert "Ещё 6" in red.ru and "посмотреть" in red.ru and "15:00" in red.ru and "12:05" not in red.ru


def test_working_threshold_is_the_one_the_owner_chose(configs):
    assert configs.thresholds.ictal_candidate_critical_min_probability == 0.8


@pytest.fixture
def report():
    from neurolens.contracts.report import Bilingual, Confidence, LLMReport, OperatingMode

    d = DetectionResult(events=[cand(0.6, 65)])
    return LLMReport(mode=OperatingMode.A_DECISION_SUPPORT, provider="t", impression=Bilingual(ru="x", uz="x"),
                     overall_confidence=Confidence(value=0.5, label_ru="x", label_uz="x"), review_findings=scan_review_findings(d, 0.8)), d


def test_protocol_shows_the_yellow_note_apart_from_the_red_one(report):
    from neurolens.layer6_interpret.protocol import render_protocol

    rep, _ = report
    text = render_protocol(rep)
    assert "ПОСМОТРЕТЬ" in text and "1:05" in text and "КРИТИЧЕСКИЕ" not in text
    assert "ПОСМОТРЕТЬ" not in render_protocol(rep.model_copy(update={"review_findings": []}))


@pytest.mark.parametrize("age", [40, 9])
def test_case_page_keeps_the_yellow_note_even_where_the_page_is_not_supported(configs, report, age):
    from neurolens.outputs.case_dictionary import load_dictionary
    from neurolens.outputs.case_model import build_case

    r = {"recording": {"patient": {"age_years": age}, "duration_s": 1200.0, "context": {}, "quality": {"flags": []}}, "events": [],
         "critical_findings": [], "review_findings": [f.model_dump(mode="json") for f in report[0].review_findings],
         "report": {"impression": {"ru": "Заключение: x.", "uz": "Xulosa: x."}}}
    c = build_case(r, load_dictionary(), configs.thresholds)
    assert c["critical"] == [] and [f["code"] for f in c["review"]] == ["seizure_review"]


def test_pilot_report_tells_a_yellow_mark_from_no_mark():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pilot_collect as pc

    def res(crit=(), review=()):
        return {"record_score": {"abnormal": True}, "events": [], "recording": {"duration_s": 1200},
                "critical_findings": [{"code": c} for c in crit], "review_findings": [{"code": c} for c in review]}

    o = pc.collect({"red": res(crit=["seizure_candidate"]), "yellow": res(review=["seizure_review"]), "none": res()},
                   [{"id": i, "conclusion": "abnormal", "seizure": "1"} for i in ("red", "yellow", "none")])
    assert o["safety"]["seizure_in_conclusion_no_critical_seizure"] == ["yellow", "none"]
    assert o["safety"]["seizure_in_conclusion_only_yellow"] == ["yellow"]
    assert o["safety"]["seizure_in_conclusion_no_mark_at_all"] == ["none"]
    assert o["secondary"]["share_with_critical"] == 0.333 and o["secondary"]["share_with_yellow"] == 0.333
    assert "программа не отметила совсем (1): none" in pc.render(o) and "только жёлтая пометка (1): yellow" in pc.render(o)


# ---- increment 204: the mark says when it falls on an activation test; its level stays
def noted(events, hv=(), photic=()):
    from neurolens.critical.safety import note_activation_tests

    d = DetectionResult(events=events)
    before = scan_critical_findings(d, candidate_min_probability=0.8)
    return before, note_activation_tests(before, d, 0.8, {"hv": list(hv), "photic": list(photic)})


def test_a_red_mark_during_deep_breathing_says_so_and_stays_red():
    a, b = noted([cand(0.9, 412), cand(0.85, 30)], hv=[(400, 580)])
    assert [f.code for f in b] == [f.code for f in a] == ["seizure_candidate"]
    new = b[0].text.ru[len(a[0].text.ru):]
    assert b[0].text.ru.startswith(a[0].text.ru) and "6:52" in new and "0:30" not in new
    assert "глубоким дыханием" in new and "вызвать приступ" in new
    assert "6:52" in b[0].text.uz[len(a[0].text.uz):] and "6:52" in b[0].text.en[len(a[0].text.en):]


def test_the_minute_after_deep_breathing_counts_and_light_is_named():
    assert "глубоким дыханием" in noted([cand(0.9, 600)], hv=[(400, 580)])[1][0].text.ru
    assert "вспышк" in noted([cand(0.9, 600)], photic=[(610, 620, 10.0)])[1][0].text.ru


def test_without_a_test_nothing_changes():
    for kw in ({}, {"hv": [(400, 580)]}, {"photic": [(100, 110, 5.0)]}):
        a, b = noted([cand(0.9, 800)], **kw)
        assert a == b
    a, b = noted([cand(0.4, 420)], hv=[(400, 580)])
    assert a == b == []
