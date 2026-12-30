"""Increment 185: a loud beginning sets the reference of amplitude too high and hides seizures: the page and the protocol say so."""
import numpy as np

from neurolens.contracts.signal import PatientInfo, UnifiedSignal
from neurolens.layer1_ingest.file_check import STANDARD_1020
from neurolens.layer6_interpret.protocol import render_protocol
from neurolens.outputs.case_dictionary import load_dictionary
from neurolens.outputs.case_model import build_case
from neurolens.pipeline import Pipeline
from test_device_exports import eeg


def analysed(gain, seconds=25, **patient):
    x = np.concatenate([eeg(), eeg(1)], axis=1)
    x[:, :seconds * 200] *= gain
    return Pipeline(provider_pref="deterministic").analyze_signal(UnifiedSignal(
        signal=x.astype(np.float32), sampling_rate_hz=200, channel_names=list(STANDARD_1020), patient=PatientInfo(**(patient or {"age_years": 40}))))


def said(out, configs):
    return [w for w in build_case(out.result_json, load_dictionary(), configs.thresholds)["warnings"] if "Начало записи" in w["ru"]]


def test_a_loud_beginning_is_said_on_the_page_and_in_the_protocol(configs):
    out = analysed(3.0)
    assert out.result_json["loud_start"] >= 1.3
    w = said(out, configs)
    assert len(w) == 1 and "пропустить приступ" in w[0]["ru"] and "miss a seizure" in w[0]["en"] and w[0]["uz"]
    assert "Начало записи" in render_protocol(out.report)


def test_an_even_recording_and_a_newborn_get_no_such_line(configs):
    even = analysed(1.0)
    assert even.result_json["loud_start"] is None and said(even, configs) == [] and "Начало записи" not in render_protocol(even.report)
    assert analysed(3.0, postmenstrual_age_weeks=40.0).result_json["loud_start"] is None
