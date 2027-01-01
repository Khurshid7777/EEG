"""Increment 220: the physician is told which electrodes gave no signal (docs/increment220_protocol.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hunt_false_calm_eeg import LEFT, TEN, count, spoil  # noqa: E402

from neurolens.contracts.signal import PatientInfo, UnifiedSignal  # noqa: E402
from neurolens.layer1_ingest.file_check import STANDARD_1020  # noqa: E402
from neurolens.layer6_interpret.protocol import render_protocol  # noqa: E402
from neurolens.outputs.case_dictionary import load_dictionary  # noqa: E402
from neurolens.outputs.case_model import build_case, electrode_note, loud_start_note  # noqa: E402
from neurolens.pipeline import Pipeline  # noqa: E402
from test_device_exports import eeg  # noqa: E402


def analysed(kind, configs):
    x = eeg()
    x = x + 25 * np.sin(2 * np.pi * 9.5 * np.arange(x.shape[1]) / 200 + np.linspace(0, 1, len(x))[:, None])      # neighbours look alike, as on a head
    x = spoil(x, list(STANDARD_1020), 200, kind, 1).astype(np.float32)
    out = Pipeline(provider_pref="deterministic").analyze_signal(UnifiedSignal(signal=x, sampling_rate_hz=200, channel_names=list(STANDARD_1020), patient=PatientInfo(age_years=40)))
    return out, build_case(out.result_json, load_dictionary(), configs.thresholds)


@pytest.mark.parametrize("kind, names", [("left6_flat", LEFT), ("left6_mains", LEFT), ("ten_flat", TEN)])
def test_silent_electrodes_are_named_first_everywhere(configs, kind, names):
    out, case = analysed(kind, configs)
    assert set(out.result_json["electrodes"]["silent"]) == set(names)
    first = case["electrodes_first"]
    assert all(n in first[g] for n in names for g in ("ru", "uz", "en")) and "ничего не доказывает" in first["ru"]
    assert first["ru"][:60] in render_protocol(out.report)


def test_a_good_recording_says_nothing(configs):
    out, case = analysed("none", configs)
    assert out.result_json["electrodes"] == {"silent": [], "unreliable": 0, "left_out": False} and not any("Датчик" in w["ru"] for w in case["warnings"])


def test_most_electrodes_unreliable(configs):
    out, case = analysed("movement", configs)
    assert out.result_json["electrodes"]["unreliable"] >= 10 and "ненадёжный" in case["warnings"][0]["ru"]


def test_words_of_the_note():
    assert electrode_note({"silent": [], "unreliable": 9}) is None and electrode_note(None) is None
    one, all_ = electrode_note({"silent": ["T5"], "unreliable": 0}), electrode_note({"silent": list(STANDARD_1020), "unreliable": 0})
    assert "Датчик T5" in one["ru"] and "Большую часть записи" in all_["ru"] and "Fp1" not in all_["ru"]
    assert "3857505149" not in loud_start_note(3857505149.4, False)["ru"] and "во много раз" in loud_start_note(3857505149.4, False)["ru"]


def test_counting():
    w = lambda i, k, v, t=(): {"id": i, "kind": k, "verdict": v, "warnings": list(t), "critical": 0}  # noqa: E731
    r = count([w(1, "clean", "abnormal", ["a"]), w(1, "muscle", "normal", ["a"]), w(1, "off60", None), w(1, "ten_flat", "normal", ["a", "b"])])
    assert r["muscle"]["silent"] == 1 and r["off60"]["withheld"] == 1 and r["ten_flat"] == {"n": 1, "abnormal": 0, "withheld": 0, "calm_told": 1, "silent": 0}


def test_left_out_electrodes_say_how_often_the_conclusion_changed():
    """Measured in increment 223: 10 of 80 cases."""
    used, out = electrode_note({"silent": TEN, "unreliable": 0}), electrode_note({"silent": TEN, "unreliable": 0, "left_out": True})
    assert all("10" in out[g] and "80" in out[g] and "80" not in used[g] for g in ("ru", "uz", "en")) and "в расчёт не взяты" in out["ru"]
