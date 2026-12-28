"""Deferred minors of the case-page review that a reader of the page would see."""
from neurolens.outputs.case_dictionary import load_dictionary
from neurolens.outputs.case_model import build_case
from neurolens.outputs.case_page import render_case
from neurolens.outputs.dynamics import _segments_plan

from test_case_model import CONFIRMED


def ev(code, conf=0.8, group="ied", ch=("C3",), lat=None):
    loc = {"channels": list(ch)}
    if lat:
        loc["lateralization"] = lat
    return {"metadata": CONFIRMED if code == "spike" else {}, "code": code, "group": group, "confidence": conf, "t_start": 1.0, "t_end": 2.0, "localization": loc}


def case(configs, events):
    r = {"recording": {"patient": {"age_years": 40}, "duration_s": 1200.0}, "events": events, "report": {"impression": {"ru": "x", "uz": "x"}}}
    return build_case(r, load_dictionary(), configs.thresholds)


def test_generalized_event_gets_no_single_side(configs):
    assert case(configs, [ev("grda", group="periodic", ch=("F3", "C3"), lat="generalized")])["findings"][0]["side"] == "none"


def test_important_findings_first_and_failed_detector_last(configs):
    f = case(configs, [ev("spike", 0.9), ev("diffuse_slowing", 0.6, "background", ()),
                       ev("burst_suppression", 0.55, "suppression", ())])["findings"]
    assert [x["code"] for x in f] == ["burst_suppression", "diffuse_slowing", "spike"]


def test_surgeon_list_holds_only_findings_worth_localising(configs):
    f = case(configs, [ev("spike"), ev("ictal_ml", 0.1, "ictal", ("C4",)), ev("focal_slowing", 0.8, "background"),
                       ev("lpds", 0.3, "periodic", ("C4",))])["findings"]
    assert {x["code"]: x["focal_evidence"] for x in f} == {"spike": False, "ictal_ml": False, "focal_slowing": True, "lpds": True}
    assert "C.findings.filter(f=>f.focal_evidence" in render_case(case(configs, []))


def test_minor_header_counts_marks_and_midline_has_no_blank(configs):
    html = render_case(case(configs, []))
    assert "C.minor.reduce((s,f)=>s+f.n,0)" in html and "filter(Boolean)" in html


def test_linked_moments_leave_half_of_the_traces_for_coverage():
    must = [100.0 * i for i in range(1, 20)]
    segs = _segments_plan(3600.0, [], 1.0, 300, must=must)          # 10 segments of 30 s
    linked = sum(any(a <= t <= b for t in must) and b - a <= 60 for a, b in segs)
    assert segs[-1][1] > 3000 and linked <= 7


def test_case_page_survives_a_plot_failure_and_never_stays_stale(demo_edf, configs, tmp_path, monkeypatch):
    from neurolens.contracts.signal import ClinicalContext, PatientInfo
    from neurolens.pipeline import pipeline as pl

    pipe = pl.Pipeline(config=configs, provider_pref="deterministic")
    res = pipe.analyze_file(demo_edf, patient=PatientInfo(age_years=55), context=ClinicalContext(recording_setting="routine"))
    (tmp_path / "case.html").write_text("старая страница", encoding="utf-8")

    def boom(*a, **k):
        raise RuntimeError("plot")

    monkeypatch.setattr(pl, "plot_montage_with_events", boom)
    paths = pipe.save_outputs(res, tmp_path)
    assert "case" in paths and "старая страница" not in paths["case"].read_text(encoding="utf-8")
