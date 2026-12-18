import json
import re

import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.outputs.regional_view import (
    build_view,
    load_norms,
    plot_regional_static,
    regional_summary,
    render_html,
)


def _signal(secs=60, fs=200.0):
    rng = np.random.default_rng(3)
    t = np.arange(int(secs * fs)) / fs
    ch = list(STANDARD_1020)
    x = 5 * rng.standard_normal((len(ch), t.size))
    for c in ("O1", "O2"):
        x[ch.index(c)] += 20 * np.sin(2 * np.pi * 10 * t)
    return x, ch, fs


RESULT = {"events": [{"code": "spike", "t_start": 12.0, "t_end": 12.1, "confidence": 0.8, "channels": ["T3", "Fz"]},
                     {"code": "spike", "t_start": 30.0, "t_end": 30.1, "confidence": 0.6, "channels": []}],
          "causal_graph": {"nodes": [{"event_code": "spike", "label_ru": "Спайк"}]},
          "report": {"impression": {"ru": "Заключение RU", "uz": "Xulosa UZ"}}, "critical_findings": []}


def test_view_regions_events_and_asymmetry_flags():
    x, ch, fs = _signal()
    v = build_view(x, ch, fs, RESULT)
    assert v["series"]["n_windows"] == 6 and len(v["pairs"]) == 7
    where = v["events"][0]["where"]
    assert {"ch": "T3", "region": "temporal", "side": "L"} in where and {"ch": "Fz", "region": "frontal", "side": "mid"} in where
    assert v["events"][1]["where"] == [] and v["events"][0]["label"] == "Спайк"
    assert set(v["asymmetry_record"]) == set(v["pairs"])
    assert all(r["flag"] in (None, "right>left", "left>right") for r in v["asymmetry_record"].values())
    s = regional_summary(v)
    assert s["relative_power_by_region"]["alpha"]["occipital"] > s["relative_power_by_region"]["alpha"]["frontal"]
    assert s["events_without_channels"] == 1 and s["events_by_region"]["temporal_L"] == 1
    assert "not source localisation" in s["level"]


def test_asymmetry_flag_outside_normative_limits():
    x, ch, fs = _signal()
    x[ch.index("O1")] *= 2                                   # left occipital much stronger (still < 200 uV) -> left>right
    v = build_view(x, ch, fs, RESULT)
    assert v["asymmetry_record"]["O1-O2"]["flag"] == "left>right"
    assert load_norms()["version"] == "regional_norms_v1"


def test_html_is_self_contained_and_data_roundtrips(tmp_path):
    x, ch, fs = _signal()
    v = build_view(x, ch, fs, RESULT, title="t</script>x")
    html = render_html(v)
    assert "/*__DATA__*/null" not in html and "<script src" not in html and "http://" not in html.replace("http://www.w3.org", "")
    m = re.search(r"const V=(\{.*?\});\n\(\(\)", html, re.DOTALL)
    back = json.loads(m.group(1))
    assert back["title"] == "t</script>x" and back["series"]["n_windows"] == 6
    assert html.count("</script>") == 1                      # the data cannot close the script tag
    png = plot_regional_static(v, tmp_path / "s.png")
    assert png.stat().st_size > 10_000


def test_pipeline_adds_regional_block():
    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.pipeline.pipeline import Pipeline

    x, ch, fs = _signal(secs=40)
    out = Pipeline(provider_pref="template", run_ica=False).analyze_signal(
        UnifiedSignal(signal=x, sampling_rate_hz=fs, channel_names=ch, duration_s=40.0, source="edf"))
    r = out.result_json["regional"]
    assert r["version"] == "regional_view_v1" and set(r["asymmetry_alpha"]) >= {"O1-O2", "T3-T4"}


def test_sparse_psg_montage_keeps_recorded_reference_and_has_no_corridor():
    rng = np.random.default_rng(9)
    fs, secs = 200.0, 90
    ch = ["F3", "F4", "C3", "C4", "O1", "O2"]
    x = 10 * rng.standard_normal((6, int(fs * secs)))
    v = build_view(x, ch, fs, {})
    assert v["series"]["reference"] == "recorded" and v["record"]["reference"] == "recorded"
    rec = v["asymmetry_record"]["C3-C4"]
    assert rec["low"] is None and rec["flag"] is None
    assert "log10_abs" in v["series"] and "sigma" in v["series"]["rel"]
    import pytest

    from neurolens.layer3_features.regional import regional_series
    with pytest.raises(ValueError):
        regional_series(x[:2], ch[:2], fs)


def test_ten_ten_names_flat_and_nan_channels():
    from neurolens.layer3_features.regional import canonical, regional_series

    x, ch, fs = _signal(secs=60)
    ch2 = [{"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}.get(c, c) for c in ch]
    s = regional_series(x, ch2, fs)
    assert {"T3", "T4", "T5", "T6"} <= set(s["channels"]) and canonical("P8") == "T6"
    flat = x.copy()
    flat[ch.index("Cz")] = 0.0                                   # flat electrode is dropped, not used as a reference leak
    s2 = regional_series(flat, ch, fs)
    assert "Cz" not in s2["channels"] and len(s2["channels"]) == len(ch) - 1
    nan = x.copy()
    nan[ch.index("F3"), 2000:2400] = np.nan                       # short gap: kept, the window is flagged
    s3 = regional_series(nan, ch, fs)
    assert "F3" in s3["channels"] and any(s3["artefact"]) and np.isfinite(np.array(s3["rel"]["alpha"])).all()
    nan[ch.index("F4"), :] = np.nan                               # mostly missing: dropped
    assert "F4" not in regional_series(nan, ch, fs)["channels"]


def test_page_script_parses_with_node(tmp_path):
    import shutil
    import subprocess

    import pytest

    if shutil.which("node") is None:
        pytest.skip("node not available")
    x, ch, fs = _signal(secs=40)
    html = render_html(build_view(x, ch, fs, RESULT))
    js = re.search(r"<script>(.*)</script>", html, re.DOTALL).group(1)
    f = tmp_path / "page.js"
    f.write_text(js, encoding="utf-8")
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_cli_regional_writes_html_and_json(tmp_path):
    from neurolens.cli import _generate_demo_edf, main

    edf = _generate_demo_edf(tmp_path / "demo.edf")
    html, js = tmp_path / "v.html", tmp_path / "v.json"
    assert main(["regional", str(edf), "--html", str(html), "--json", str(js)]) == 0
    assert "regional_view_v1" in html.read_text(encoding="utf-8")
    assert json.loads(js.read_text())["version"] == "regional_view_v1"


def test_page_escapes_labels_channels_and_title():
    x, ch, fs = _signal(secs=40)
    res = {"events": [{"code": "spike", "t_start": 12.0, "t_end": 12.1, "confidence": 0.8,
                       "channels": ["<img src=x onerror=1>", "T3"]}],
           "causal_graph": {"nodes": [{"event_code": "spike", "label_ru": "<img src=x onerror=1>"}]}}
    html = render_html(build_view(x, ch, fs, res, title="<script>1</script>"))
    assert "const esc=" in html and "esc(evLbl(e))" in html and "esc(e.channels.join" in html
    assert html.count("<script>") == 1 and html.count("</script>") == 1      # title/label text cannot open or close a script


def test_page_has_event_confidence_filter():
    x, ch, fs = _signal(secs=40)
    html = render_html(build_view(x, ch, fs, RESULT))
    assert 'id="conf"' in html and "visEv()" in html and "st.minConf" in html


def test_montage_check_in_pipeline_and_page_warning():
    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.pipeline.pipeline import Pipeline

    x, ch, fs = _signal(secs=40)
    pipe = Pipeline(provider_pref="template", run_ica=False)
    ok = pipe.analyze_signal(UnifiedSignal(signal=x, sampling_rate_hz=fs, channel_names=ch, duration_s=40.0, source="edf"))
    assert ok.result_json["montage_check"]["suspect"] is False
    swap = {"O1": "Fp1", "Fp1": "O1", "O2": "Fp2", "Fp2": "O2"}
    bad = pipe.analyze_signal(UnifiedSignal(signal=x, sampling_rate_hz=fs, channel_names=[swap.get(c, c) for c in ch],
                                            duration_s=40.0, source="edf"))
    assert bad.result_json["montage_check"]["suspect"] is True
    html = render_html(build_view(x, [swap.get(c, c) for c in ch], fs, bad.result_json))
    assert "mcwarn" in html and '"suspect":true' in html.replace(" ", "")


def test_export_events_tsv_and_edf_roundtrip(tmp_path):
    import pyedflib

    from neurolens.outputs.export_events import event_rows, write_events_edf, write_events_tsv

    res = {"events": [{"code": "spike", "t_start": 12.5, "t_end": 12.6, "confidence": 0.8, "channels": ["T7", "Fz"],
                       "evidence": {"ied_probability_learned": 0.123}},
                      {"code": "ictal_ml", "t_start": 3.0, "t_end": 9.0, "confidence": 0.4, "channels": []}]}
    rows = event_rows(res)
    assert [r["trial_type"] for r in rows] == ["ictal_ml", "spike"]                 # sorted by onset
    assert rows[1]["regions"] == "temporal,frontal" and rows[1]["learned_probability"] == "0.123" and rows[0]["channels"] == "n/a"
    tsv = write_events_tsv(res, tmp_path / "events.tsv").read_text(encoding="utf-8").splitlines()
    assert tsv[0].split("\t")[:3] == ["onset", "duration", "trial_type"] and len(tsv) == 3
    edf = write_events_edf(res, 60.0, tmp_path / "events.edf")
    r = pyedflib.EdfReader(str(edf))
    try:
        onsets, _durs, texts = r.readAnnotations()
        assert sorted(round(float(o), 2) for o in onsets) == [3.0, 12.5]
        assert any(t.startswith("spike; ch=T7,Fz") for t in texts) and abs(r.getFileDuration() - 60) < 1.5
    finally:
        r.close()


def test_save_outputs_writes_event_exports(tmp_path):
    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.pipeline.pipeline import Pipeline

    x, ch, fs = _signal(secs=40)
    pipe = Pipeline(provider_pref="template", run_ica=False)
    out = pipe.analyze_signal(UnifiedSignal(signal=x, sampling_rate_hz=fs, channel_names=ch, duration_s=40.0, source="edf"))
    paths = pipe.save_outputs(out, tmp_path)
    assert paths["events_tsv"].exists() and paths["events_edf"].exists()
    assert paths["events_tsv"].read_text(encoding="utf-8").splitlines()[0].startswith("onset\tduration\ttrial_type")


def test_procedures_intervals_reach_the_page():
    from neurolens.contracts.signal import Marker, UnifiedSignal
    from neurolens.pipeline.pipeline import Pipeline

    x, ch, fs = _signal(secs=120)
    marks = [Marker(onset_s=0, text="Eyes closed"), Marker(onset_s=40, text="Eyes open"), Marker(onset_s=70, text="HV start"),
             Marker(onset_s=100, text="HV end"), Marker(onset_s=105, text="Photic 6 Hz")]
    out = Pipeline(provider_pref="template", run_ica=False).analyze_signal(
        UnifiedSignal(signal=x, sampling_rate_hz=fs, channel_names=ch, duration_s=120.0, source="edf", markers=marks))
    iv = out.result_json["procedures"]["intervals_s"]
    assert iv["eyes_closed"] and iv["hv"] == [[70.0, 100.0]] and iv["photic"][0][2] == 6.0
    v = build_view(x, ch, fs, out.result_json)
    assert v["procedures"]["intervals"]["hv"] == [[70.0, 100.0]]
    html = render_html(v)
    assert "hasP" in html and "L0.hvl" in html
    assert build_view(x, ch, fs, {})["procedures"] is None


def test_monitor_alarms_on_the_page_with_regional_shift():
    x, ch, fs = _signal(secs=120)
    rng = np.random.default_rng(5)
    a, b = int(60 * fs), int(80 * fs)
    for c in ("T3", "F7"):  # left temporal rhythmic burst during the alarm
        x[ch.index(c), a:b] += 60 * np.sin(2 * np.pi * 6 * np.arange(b - a) / fs) + rng.standard_normal(b - a)
    mon = {"alarms": [{"id": "a1", "type": "seizure", "severity": "critical", "t_start": 60.0, "t_end": 80.0, "confidence": 0.9,
                       "channels": ["T3", "F7"], "message": {"ru": "<b>Тревога</b>", "uz": "Signal"}, "is_critical_finding": True}],
           "seizure_burden": {"n_seizures": 1, "seizure_fraction": 0.17, "status_epilepticus_suspected": False},
           "alarms_per_hour": 30.0, "false_alarm_budget_per_hour": 10.0, "within_budget": False, "warnings": ["w<1>"]}
    v = build_view(x, ch, fs, {}, monitor=mon)
    al = v["monitor"]["alarms"][0]
    assert al["where"] and al["shift"][0]["region"] == "temporal" and al["shift"][0]["side"] == "L" and al["shift"][0]["d_log10"] > 0.3
    html = render_html(v)
    assert "<b>Тревога</b>" not in html and "MON" in html          # escaped JSON, lane drawn
    assert build_view(x, ch, fs, {})["monitor"] is None
    assert build_view(x, ch, fs, {}, monitor={"alarms": []})["monitor"] is None


def test_burden_trend_bins_long_record():
    from neurolens.outputs.regional_view import _burden_trend
    al = [{"type": "seizure", "t0": 600.0, "t1": 660.0}, {"type": "iic", "t0": 1000.0, "t1": 1010.0}]
    t = _burden_trend(al, 3600.0)
    assert t["bin_s"] == 75.0 and len(t["seizure_fraction"]) == 48 and t["peak_bin"] == 8
    assert t["peak_fraction"] == 0.8 and sum(t["alarm_count"]) == 2
    assert _burden_trend([], 600.0)["peak_bin"] is None and _burden_trend(al, 0) is None


def test_global_relative_metric_in_page():
    x, ch, fs = _signal()
    html = render_html(build_view(x, ch, fs, {}))
    assert "gMean" in html and "m_g" in html and "['rel','abs','z','g']" in html


def test_common_alpha_lane():
    from neurolens.outputs.regional_view import _common_alpha
    x, ch, fs = _signal(secs=120)
    t = np.arange(x.shape[1]) / fs
    env = 1.0 + 0.8 * np.sin(2 * np.pi * t / 40.0)                    # slow common modulation of the alpha amplitude in every channel
    ph = np.random.default_rng(9).uniform(0, 2 * np.pi, (x.shape[0], 1))   # independent phases: survives the common-average reference
    x = x + 15 * env[None, :] * np.sin(2 * np.pi * 10 * t[None, :] + ph)
    v = build_view(x, ch, fs, {})
    ca = v["common_alpha"]
    assert ca is not None and ca["share"] > 0.5 and len(ca["z"]) == v["series"]["n_windows"] and ca["n_cells"] >= 6
    zs = np.array([z for z in ca["z"] if z is not None])
    assert abs(zs.mean()) < 0.1 and 0.8 < zs.std() < 1.2
    html = render_html(v)
    assert "V.common_alpha" in html and "canote" in html
    # sleep records and sparse montages do not get the lane
    assert build_view(x, ch, fs, {"sleep_staging": {"hypnogram": ["W"] * 4}})["common_alpha"] is None
    assert _common_alpha({"channels": ["O1", "O2", "Fz"], "log10_abs": {"alpha": [[1.0] * 12] * 3}, "artefact": [False] * 12}) is None


def test_phase3_page_has_brain_mechanisms_and_export(tmp_path):
    from pathlib import Path
    tpl = (Path(__file__).resolve().parents[1] / "src/neurolens/outputs/regional_view.html").read_text(encoding="utf-8")
    for token in ("function buildBrain", "function buildMech", "function exportPNG", "function toggleRecord", "window.print()", "@media print",
                  "tmevid", "exdisc", "pointer-events:none"):
        assert token in tpl, token
    # every UZ key used by the RU block exists
    for key in ("tbrain", "tmech", "tmevid", "tmdiag", "exdisc", "expng", "exprn"):
        assert tpl.count(key + ":") >= 2, key


def _p4_series(n=60, ws=30.0):
    ch = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "T3", "T4"]
    rng = np.random.default_rng(0)
    arr = {b: 1.0 + 0.1 * rng.standard_normal((len(ch), n)) for b in ("delta", "theta", "alpha", "beta", "sigma")}
    return {"channels": ch, "reference": "car", "win_s": ws, "n_windows": n, "duration_s": n * ws, "artefact": [False] * n,
            "bad_windows_by_channel": {}, "log10_abs": {k: v.tolist() for k, v in arr.items()}, "rel": {}}


def test_sleep_panel_architecture_and_stage_power():
    from neurolens.outputs.phase4 import sleep_panel
    s = _p4_series()
    hyp = ["W"] * 10 + ["N1"] * 10 + ["N2"] * 20 + ["N3"] * 10 + ["REM"] * 10
    for i, row in enumerate(s["log10_abs"]["delta"]):
        for w in range(40, 50):
            row[w] += 1.0                       # N3: more delta
    p = sleep_panel(s, hyp)
    a = p["architecture"]
    assert a["tst_min"] == 25.0 and a["sol_min"] == 5.0 and a["n2_latency_min"] == 10.0 and a["rem_latency_min"] == 25.0
    assert abs(a["sleep_efficiency_percent"] - 100 * 50 / 60) < 0.2
    assert p["per_stage"]["N3"]["frontal_delta_log10"] > p["per_stage"]["N2"]["frontal_delta_log10"] + 0.8
    assert sleep_panel(s, None) is None


def test_shift_summary_detects_rise_and_needs_enough_windows():
    from neurolens.outputs.phase4 import shift_summary
    s = _p4_series(n=120, ws=10.0)
    for row in s["log10_abs"]["theta"]:
        for w in range(60, 120):
            row[w] += 0.5
    r = shift_summary(s, None, span_s=600.0)
    top = r["biggest"][0]
    assert top["band"] == "theta" and 0.4 < top["d_log10"] < 0.6 and r["span_s"] == 600.0
    assert shift_summary(_p4_series(n=8, ws=10.0), None) is None


def test_compare_series_difference_warnings_and_drift():
    from neurolens.outputs.compare_view import render_compare_html
    from neurolens.outputs.compare_view import render_compare_html
    from neurolens.outputs.phase4 import compare_series
    a, b = _p4_series(), _p4_series()
    b["log10_abs"]["alpha"] = (np.asarray(b["log10_abs"]["alpha"]) - 0.5).tolist()
    b["reference"] = "recorded"
    c = compare_series(a, b, ("v1", "v2"))
    assert "reference_differs" in c["warnings"] and "state_not_checked" in c["warnings"]
    al = [x for x in c["cells"] if x["band"] == "alpha"]
    assert al and all(-0.7 < x["d_log10"] < -0.3 and x["above_drift"] for x in al)
    assert not any(x["above_drift"] for x in c["cells"] if x["band"] == "delta")
    html = render_compare_html(c, "<script>alert(1)</script>")
    assert "<script>alert(1)" not in html and "&lt;script&gt;" in html
    import pytest
    with pytest.raises(ValueError):
        compare_series({**a, "channels": ["Fp1", "Fp2"]}, b)


def test_page_carries_phase4_blocks_and_monitor_trend_survives():
    from pathlib import Path
    tpl = (Path(__file__).resolve().parents[1] / "src/neurolens/outputs/regional_view.html").read_text(encoding="utf-8")
    assert "function p4Render" in tpl and 'id="p4card"' in tpl
    import neurolens.outputs.regional_view as rv
    src = Path(rv.__file__).read_text(encoding="utf-8")
    assert src.count("def _monitor(") == 1 and src.count("def _alarm_shift(") == 1
    m = rv._monitor({"alarms": [{"id": "1", "type": "seizure", "severity": "high", "t_start": 10.0, "t_end": 50.0, "confidence": 0.9,
                                 "channels": ["C3"], "message": {}}], "seizure_burden": 0.1}, _p4_series(n=12, ws=10.0))
    assert m["trend"] is not None


def test_compare_page_hides_marker_by_default():
    from neurolens.outputs.compare_view import render_compare_html
    from neurolens.outputs.compare_view import render_compare_html
    from neurolens.outputs.phase4 import compare_series
    a, b = _p4_series(), _p4_series()
    c = compare_series(a, b)
    assert "const SM=false;" in render_compare_html(c) and "const SM=true;" in render_compare_html(c, show_marker=True)


def test_between_session_reference_applies_only_under_its_conditions():
    from neurolens.outputs.compare_view import load_reference, reference_applies, render_compare_html
    from neurolens.outputs.compare_view import render_compare_html
    from neurolens.outputs.phase4 import compare_series
    ref = load_reference()
    assert ref and len(ref["table"]) == 50 and all(v["rci"] > 0 for v in ref["table"].values())
    a = _p4_series(n=15, ws=4.0)
    ch = a["channels"]
    c = compare_series(a, _p4_series(n=15, ws=4.0))
    assert not reference_applies(c, ref)                       # only 8 shared channels (< 18)
    c["shared_channels"] = [f"E{i}" for i in range(19)]
    assert reference_applies(c, ref)
    html = render_compare_html(c)
    assert "const REFOK=true;" in html and '"occipital|L|alpha"' in html
    assert 'id="lim"' in html and "не означает отсутствия изменения" in html and "bildirmaydi" in html   # limitation shown regardless of reference applicability
    c["duration_s"] = [300.0, 300.0]
    assert "const REFOK=false;" in render_compare_html(c) and ch


def test_delta_rise_note_is_wired_and_gated():
    from neurolens.outputs.compare_view import render_compare_html
    from neurolens.outputs.phase4 import compare_series
    c = compare_series(_p4_series(n=15, ws=4.0), _p4_series(n=15, ws=4.0))
    html = render_compare_html(c)
    assert 'id="dlt"' in html and "m>=0.415" in html and "ожидает клинической оценки" in html and "REFOK&&D.length===10" in html


def test_theta_beta_profile_note_is_wired_and_gated():
    from neurolens.outputs.compare_view import render_compare_html
    from neurolens.outputs.phase4 import compare_series
    html = render_compare_html(compare_series(_p4_series(n=15, ws=4.0), _p4_series(n=15, ws=4.0)))
    assert 'id="prf"' in html and "[0.252" in html.replace("'theta',0.252", "[0.252") or "0.252" in html
    assert "0.193" in html and "REFOK&&Q.length===10" in html and "мышечный артефакт" in html and "ожидает клинической оценки" in html


def test_compare_print_stylesheet_light_and_disclaimer():
    from neurolens.outputs.compare_view import render_compare_html
    cmp = {"cells": [], "warnings": [], "shared_channels": [], "labels": ["A", "B"]}
    h = render_compare_html(cmp, "t")
    assert "@page" in h and "--bg:#fff" in h.split("@media print")[1] and 'id="pf"' in h and "не диагноз" in h
    assert "print-color-adjust:exact" in h.split("@media print")[1]      # heat-map colours must survive "background graphics: off"


def test_compare_thresholds_come_from_registry():
    import json as _j
    from pathlib import Path as _P

    from neurolens.outputs.compare_view import load_markers, render_compare_html
    reg = _j.loads((_P(__file__).resolve().parents[1] / "configs/norms/interpretation_markers_v1.json").read_text(encoding="utf-8"))
    mk = load_markers()
    assert mk["version"] == reg["version"] and (mk["delta_rise"], mk["theta_rise"], mk["beta_rise"]) == (0.415, 0.252, 0.193)
    h = render_compare_html({"cells": [], "warnings": [], "shared_channels": [], "labels": ["A", "B"]}, "t")
    assert "m>=0.415" in h and "['theta',0.252," in h and "['beta',0.193," in h and "interpretation_markers_v1" in h and "__TH_" not in h and "__MKV__" not in h
