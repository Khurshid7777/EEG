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
    assert "объяснения не проверены врачом" in html and "o‘zbekcha matn tekshirilmagan" in html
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


def _page(result_json, configs, tmp_path):
    from neurolens.outputs.case_page import write_case

    return write_case(tmp_path, result_json, None, configs.thresholds).read_text(encoding="utf-8")


def test_brain_only_where_the_map_is_shown(configs, tmp_path):
    from test_case_model import result

    adult, child = _page(result(events=[], age=40), configs, tmp_path), _page(result(events=[], age=9), configs, tmp_path)
    assert '"electrodes"' in adult and "function createBrain" in adult and "FreeSurfer Software License Agreement" in adult
    assert '"electrodes"' not in child and "function createBrain" not in child and len(child) < 200_000
    assert len(adult.encode()) < 1_500_000


def test_page_needs_no_network(configs, tmp_path):
    from test_case_model import result

    html = _page(result(events=[], age=40), configs, tmp_path)
    code = html.split("const LICENSES=")[0].replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in code and "https://" not in code and "src=" not in code and "fetch(" not in code


def test_every_page_has_its_own_number(configs, tmp_path):
    import re

    from test_case_model import result

    ids = {re.search(r'"page_id": "(\w{32})"', _page(result(events=[], age=40), configs, tmp_path)).group(1) for _ in range(2)}
    assert len(ids) == 2


def test_blocked_conclusion_shows_no_brain_and_no_checks(configs, tmp_path):
    import re

    from test_case_model import result

    r = result(events=[], age=40, flags=["amplitude_implausible:0.1uV"])
    html = _page(r, configs, tmp_path)
    assert '"cortex": null' in html and "function createBrain" not in html and not re.search(r'"blocked_reason": null', html)
