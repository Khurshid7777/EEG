"""Findings of the final review of the case-page branch."""
from neurolens.api.deid import deidentify_result
from neurolens.layer5_reasoning.clinico_eeg import clinico_eeg
from neurolens.outputs.case_dictionary import load_dictionary
from neurolens.outputs.case_model import build_case
from neurolens.outputs.case_page import _curve, render_case
from neurolens.outputs.export_events import write_events_edf


from test_case_model import CONFIRMED

def ev(code, conf, side="L", region="temporal"):
    return {"code": code, "conf": conf, "where": [{"ch": "T3", "region": region, "side": side}]}


def test_unreliable_marks_cannot_make_a_symptom_supported():
    for marks in ([ev("spike", 0.9)], [ev("ictal_ml", 0.47)], [ev("spike", 0.9), ev("ictal_ml", 0.1)]):
        assert clinico_eeg(["афазия"], marks)["rows"][0]["verdict"] == "weak"
    assert clinico_eeg(["афазия"], [ev("spike", 0.9, side="R")])["rows"][0]["verdict"] == "no_eeg_correlate"
    assert clinico_eeg(["афазия"], [ev("focal_slowing", 0.8)])["rows"][0]["verdict"] == "supports"
    assert clinico_eeg(["афазия"], [ev("lpds", 0.3)])["rows"][0]["verdict"] == "supports"


def test_deidentification_masks_symptom_copies():
    r = {"recording": {}, "clinico_eeg": {"rows": [{"symptom": "афазия, тел. +998 90 123 45 67"}]}}
    assert "123 45 67" not in deidentify_result(r)[0]["clinico_eeg"]["rows"][0]["symptom"]


def _case(configs, events):
    r = {"recording": {"patient": {"age_years": 40}, "duration_s": 1200.0}, "events": events,
         "report": {"impression": {"ru": "x", "uz": "x"}}}
    return build_case(r, load_dictionary(), configs.thresholds)


def _event(code="spike", conf=0.8, t0=10.0, t1=11.0):
    return {"metadata": CONFIRMED if code == "spike" else {}, "code": code, "group": "ied", "confidence": conf, "t_start": t0, "t_end": t1, "localization": {"channels": ["C3"]}}


def test_empty_note_only_when_true(configs):
    assert "не отметила" in _case(configs, [])["empty_note"]["ru"]
    weak = _case(configs, [_event(conf=0.1)])
    assert "не отметила" not in weak["empty_note"]["ru"] and "слабые" in weak["empty_note"]["ru"]
    assert _case(configs, [_event()])["empty_note"] is None


def test_critical_heading_and_verdict_basis_do_not_overstate(configs):
    html = render_case(_case(configs, []))
    assert "действуйте сразу" not in html and "darhol harakat" not in html
    assert "проверен ограниченно" not in html and "el('details');x.append(el('summary',L.basis)" not in html


def test_whole_record_finding_has_no_window_link(configs):
    f = _case(configs, [_event("focal_slowing", t0=0.0, t1=1200.0)])["findings"][0]
    assert f["whole_record"] is True
    assert _curve({"raw": None, "record": {"win_s": 10.0}}, f) is None
    assert _case(configs, [_event()])["findings"][0]["whole_record"] is False


def test_edf_annotation_keeps_confidence_and_never_cuts_the_channel_list(tmp_path):
    import pyedflib

    chans = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8"]
    r = {"events": [{"code": "firda", "t_start": 1.0, "t_end": 2.0, "confidence": 0.8, "localization": {"channels": chans}},
                    {"code": "spike", "t_start": 3.0, "t_end": 3.1, "confidence": 0.7, "localization": {"channels": ["C3"]}}]}
    rd = pyedflib.EdfReader(str(write_events_edf(r, 10.0, tmp_path / "e.edf")))
    try:
        texts = list(rd.readAnnotations()[2])
    finally:
        rd.close()
    assert texts == ["firda; conf=0.800; ch=12 channels", "spike; ch=C3; conf=0.700"]
