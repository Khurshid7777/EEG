import numpy as np

from neurolens.contracts.signal import ClinicalContext, PatientInfo
from neurolens.outputs.case_dictionary import load_dictionary
from neurolens.outputs.case_model import build_case
from neurolens.outputs.case_page import render_case
from neurolens.outputs.dynamics import raw_segments
from neurolens.pipeline.pipeline import Pipeline


def test_page_has_banners_empty_text_and_escapes(configs):
    r = {"recording": {"patient": {"age_years": 40}, "duration_s": 1200.0}, "events": [], "report": {"impression": {"ru": "x", "uz": "x"}},
         "clinico_eeg": {"rows": [{"symptom": "<script>alert(1)</script>", "verdict": "unrecognised"}]}}
    html = render_case(build_case(r, load_dictionary(), configs.thresholds))
    assert "объяснения не проверены врачом" in html and "узбекский текст не проверен" in html
    assert '"empty_note": {"ru": "Система не отметила' in html
    assert "<script>alert(1)" not in html


def test_requested_moment_is_inside_a_raw_segment():
    ch = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
    x = np.random.default_rng(0).standard_normal((len(ch), 200 * 3600))
    raw = raw_segments(x, ch, 200.0, must=[1805.0])
    assert any(s["t0"] <= 1805.0 < s["t0"] + s["n"] / raw["fs"] for s in raw["segments"])
    assert not raw["whole_record"]


def _run(demo_edf, configs, out):
    pipe = Pipeline(config=configs, provider_pref="deterministic")
    res = pipe.analyze_file(demo_edf, patient=PatientInfo(age_years=55), context=ClinicalContext(recording_setting="routine"))
    return pipe.save_outputs(res, out)


def test_save_outputs_writes_the_case_page(demo_edf, configs, tmp_path):
    paths = _run(demo_edf, configs, tmp_path)
    assert paths["case"].name == "case.html" and paths["case"].parent == paths["regional_view"].parent
    assert "regional_view.html#w=" in paths["case"].read_text(encoding="utf-8")


def test_case_page_failure_does_not_break_the_run(demo_edf, configs, tmp_path, monkeypatch):
    import neurolens.outputs.case_page as cp

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(cp, "write_case", boom)
    paths = _run(demo_edf, configs, tmp_path)
    assert "case" not in paths and "boom" in (tmp_path / "case_error.txt").read_text(encoding="utf-8")
    assert paths["causal_graph"].exists()


def test_page_carries_the_map(demo_edf, configs, tmp_path):
    html = _run(demo_edf, configs, tmp_path)["case"].read_text(encoding="utf-8")
    assert '"map": {"zones"' in html and "Зона — это электроды на коже головы" in html
    assert "это не значит, что зона здорова" in html
