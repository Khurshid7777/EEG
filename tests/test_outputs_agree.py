"""Increment 221: the case page, the protocol, the PDF and the tables say the same (docs/increment221_protocol.md)."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hunt_false_calm_eeg import LEFT, spoil  # noqa: E402

from neurolens.contracts.signal import ClinicalContext, PatientInfo, UnifiedSignal  # noqa: E402
from neurolens.layer1_ingest.file_check import STANDARD_1020  # noqa: E402
from neurolens.outputs.case_dictionary import load_dictionary  # noqa: E402
from neurolens.outputs.case_model import build_case  # noqa: E402
from neurolens.outputs.export_events import event_rows  # noqa: E402
from neurolens.pipeline import Pipeline  # noqa: E402
from neurolens.pipeline.pipeline import _electrodes, tag_silent  # noqa: E402
from test_device_exports import eeg  # noqa: E402

NAMES = list(STANDARD_1020)


def head(kind="none", mains_on=(), age=40, seconds=None):
    x = eeg()
    t = np.arange(x.shape[1]) / 200
    x = x + 25 * np.sin(2 * np.pi * 9.5 * t + np.linspace(0, 1, len(x))[:, None])
    x = spoil(x, NAMES, 200, kind, 1)
    for c in mains_on:
        x[NAMES.index(c)] += 120 * np.sin(2 * np.pi * 50 * t)
    return UnifiedSignal(signal=x.astype(np.float32), sampling_rate_hz=200, channel_names=NAMES, patient=PatientInfo(age_years=age))


def run(sig, tmp_path=None):
    p = Pipeline(provider_pref="deterministic")
    out = p.analyze_signal(sig)
    return out, (p.save_outputs(out, tmp_path) if tmp_path else None), build_case(out.result_json, load_dictionary(), p.cfg.thresholds)


def test_mains_over_a_living_signal_is_not_silence():
    from neurolens.layer2_preprocess import apply_filters
    from neurolens.pipeline.config_loader import load_configs

    f = load_configs().filters
    live, dead = head(mains_on=LEFT), head("left6_mains")
    assert _electrodes(live, apply_filters(live, f), [])["silent"] == []
    assert set(_electrodes(dead, apply_filters(dead, f), [])["silent"]) == set(LEFT)


def test_dead_electrodes_are_dead_on_every_page(tmp_path):
    out, paths, case = run(head("left6_flat"), tmp_path)
    q = out.result_json["quality_map"]
    flat = {c: q["share"]["flat"][i] for i, c in enumerate(q["channels"])}
    assert all(flat[c] == 1 for c in LEFT)
    page = Path(paths["regional_view"]).read_text(encoding="utf-8")
    assert "не меньше половины записи молчали" in page
    html = Path(paths["case"]).read_text(encoding="utf-8")
    assert '"poor": true' in html or '"poor":true' in html


def test_marks_on_silent_electrodes_are_tagged_and_told():
    ev = lambda code, ch, **k: {"code": code, "t_start": 1.0, "t_end": 5.0, "confidence": 0.9, "group": "ictal", "channels": ch, "localization": {"channels": ch, **k}, "metadata": {}}  # noqa: E731
    r = {"electrodes": {"silent": ["F3", "C3"], "unreliable": 0}, "events": [ev("ictal_ml", ["F3", "C3"]), ev("focal_slowing", ["F4"]), ev("focal_slowing", ["O2"]), ev("ictal_ml", ["F3", "F4"])]}
    tag_silent(r)
    assert [e["metadata"].get("silent_electrodes") for e in r["events"]] == ["own", "partner", None, None]


def test_silent_mark_is_no_focus_for_the_surgeon(configs):
    out, _, _ = run(head())
    r = out.result_json
    r["electrodes"] = {"silent": ["F3"], "unreliable": 0}
    r["events"] = [{"code": "focal_slowing", "t_start": 0.0, "t_end": 50.0, "confidence": 0.9, "group": "background", "localization": {"channels": ["F4"], "lateralization": "right"}, "metadata": {"silent_electrodes": "partner"}}]
    f = build_case(r, load_dictionary(), configs.thresholds)["findings"][0]
    assert f["silent"] and not f["focal_evidence"]


def test_empty_recording_is_called_empty_before_the_alarm(tmp_path):
    out, paths, case = run(head("off60"), tmp_path)
    assert case["empty_first"] and "сигнала нет" in case["empty_first"]["ru"]
    for c in out.report.critical_findings:
        if "suppression" in c.code:
            assert "сигнала нет" in c.text.ru and c.text.uz and "no signal" in c.text.en
    f = [x for x in case["findings"] + case["minor"] if x["code"] == "burst_suppression"]
    assert all(not x["whole_record"] for x in f)


def test_every_warning_of_the_page_is_in_the_protocol(configs):
    from scipy.signal import butter, sosfiltfilt

    s = head()
    x = sosfiltfilt(butter(4, 1.2, "highpass", fs=200, output="sos"), np.asarray(s.signal, float), axis=1)
    out, _, case = run(s.model_copy(update={"signal": x.astype(np.float32), "context": ClinicalContext(sedatives=["propofol"])}))
    said = out.protocol_text
    assert case["warnings"]
    for w in case["warnings"]:
        assert w["ru"][:50] in said, w["ru"]


def test_labels_warning_reaches_the_protocol(monkeypatch):
    import neurolens.layer3_features.regional as regional

    monkeypatch.setattr(regional, "montage_sanity", lambda *a, **k: {"available": True, "suspect": True})
    out, _, case = run(head())
    assert any("перепутаны" in w["ru"] for w in case["warnings"]) and "перепутаны" in out.protocol_text
    assert not any("седативными" in w["ru"] for w in case["warnings"]), "the remark about sedation only where sedation is given"


def test_a_child(tmp_path):
    out, paths, case = run(head(age=6), tmp_path)
    assert not case["supported"] and "протокол" in case["unsupported_note"]["ru"].lower() and "младше 18" in out.protocol_text
    import json

    assert json.loads(json.dumps(out.result_json))["recording"]["patient"]["age_years"] == 6
    assert '"age_years": 6' in Path(paths["regional_view"]).read_text(encoding="utf-8") or '"age_years":6' in Path(paths["regional_view"]).read_text(encoding="utf-8")


def test_confidence_is_called_what_it_is():
    out, _, _ = run(head())
    t = out.protocol_text
    assert "не вероятность" in t and "Уверенность /" not in t


def test_learned_rating_reaches_the_table():
    e = {"code": "spike", "t_start": 1, "t_end": 1.1, "confidence": .8, "evidence": [], "metadata": {"ied_probability_learned": .97}, "localization": {"channels": ["F7"]}}
    assert event_rows({"events": [e]})[0]["learned_probability"] == "0.970"


def test_no_urgent_marks_is_said_and_the_recording_is_named(configs):
    _, _, case = run(head())
    assert case["critical"] == case["review"] == [] and "не исключает" in case["nothing_urgent"]["ru"]
    assert case["recording"]["age"] == 40 and case["recording"]["minutes"] > 3


def test_uzbek_reliability_is_cut_from_the_conclusion():
    from neurolens.outputs.case_model import _split_verdict

    main, basis = _split_verdict({"ru": "А. (Разделение «норма/отклонения» x)", "uz": "B. («Norma/og‘ish» ajratilishi x)", "en": None})
    assert main["uz"] == "B." and basis["uz"].startswith("(«Norma")


@pytest.mark.parametrize("lat, ru", [("right", "справа"), ("left", "слева"), ("bilateral", "с двух сторон")])
def test_side_words(lat, ru):
    from neurolens.layer6_interpret.deterministic_provider import side_words

    assert side_words(lat, [])[0] == ru


def test_four_silent_electrodes_are_told_before_the_conclusion(configs):
    _, _, case = run(head("left6_flat"))
    page = (Path(__file__).resolve().parents[1] / "src/neurolens/outputs/case_page.html").read_text(encoding="utf-8")
    assert case["electrodes_first"] and not any("Датчики" in w["ru"] for w in case["warnings"]) and page.index("electrodes-first") < page.index("L.main,'k'")
