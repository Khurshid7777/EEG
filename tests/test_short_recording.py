"""Increment 176: under the shortest length of the regulation (3 min) there is no conclusion; what was found stays."""
import numpy as np
import pytest

from neurolens.contracts.signal import PatientInfo, UnifiedSignal
from neurolens.layer1_ingest.file_check import STANDARD_1020
from neurolens.layer6_interpret.protocol import render_protocol
from neurolens.outputs.case_dictionary import load_dictionary
from neurolens.outputs.case_model import build_case
from neurolens.pipeline import Pipeline
from test_device_exports import eeg


def analysed(seconds, **patient):
    x = eeg()[:, :int(seconds * 200)].astype(np.float32)
    return Pipeline(provider_pref="deterministic").analyze_signal(UnifiedSignal(
        signal=x, sampling_rate_hz=200, channel_names=list(STANDARD_1020), patient=PatientInfo(**(patient or {"age_years": 40}))))


def test_a_recording_of_two_minutes_gets_no_conclusion(configs):
    out = analysed(120)
    said = out.report.impression
    assert "Заключение не выведено" in said.ru and "2:00" in said.ru and "3 мин" in said.ru and "No conclusion" in said.en and said.uz
    assert "не выделено" not in render_protocol(out.report) and out.result_json["record_score"]["withheld"] == "too_short"
    case = build_case(out.result_json, load_dictionary(), configs.thresholds)
    assert case["verdict"] is None and "3 мин" in case["blocked_reason"]["ru"]


def test_a_recording_of_three_minutes_keeps_it():
    assert "не выведено" not in analysed(180).report.impression.ru


@pytest.mark.parametrize("seconds", [0.5, 2])
def test_a_scrap_of_a_recording_is_refused_with_a_reason(seconds):
    with pytest.raises(ValueError, match="слишком короткая"):
        analysed(seconds)


def test_a_withheld_conclusion_keeps_what_was_said_about_the_drugs():
    from neurolens.contracts.signal import ClinicalContext

    sig = UnifiedSignal(signal=eeg()[:, :24000].astype(np.float32), sampling_rate_hz=200, channel_names=list(STANDARD_1020),
                        patient=PatientInfo(age_years=40), context=ClinicalContext(sedatives=["propofol"]))
    text = render_protocol(Pipeline(provider_pref="deterministic").analyze_signal(sig).report)
    assert "Заключение не выведено" in text and "Указаны седативные препараты" in text
