"""Increment 177: when the page gives no conclusion, the protocol and the PDF text give none either."""
import numpy as np
import pytest

from neurolens.contracts.signal import ClinicalContext, PatientInfo, UnifiedSignal
from neurolens.layer1_ingest.file_check import STANDARD_1020
from neurolens.layer6_interpret.protocol import render_protocol
from neurolens.outputs.case_dictionary import load_dictionary
from neurolens.outputs.case_model import build_case
from neurolens.pipeline import Pipeline
from test_device_exports import eeg

BAD = {"units too small": (0.001, 19, "implausible_amplitude"), "units too large": (1000.0, 19, "implausible_amplitude"), "two electrodes": (1.0, 2, "few_channels")}


@pytest.mark.parametrize("name", BAD)
def test_no_output_gives_the_conclusion_the_page_withholds(configs, name):
    scale, n, why = BAD[name]
    out = Pipeline(provider_pref="deterministic").analyze_signal(UnifiedSignal(
        signal=(eeg()[:n] * scale).astype(np.float32), sampling_rate_hz=200, channel_names=list(STANDARD_1020[:n]),
        patient=PatientInfo(age_years=40), context=ClinicalContext(sedatives=["propofol"])))
    page = build_case(out.result_json, load_dictionary(), configs.thresholds)
    text = render_protocol(out.report)
    print(out.result_json["recording"]["quality"]["flags"], out.report.impression.ru, out.report.escalation_reason)
    assert page["verdict"] is None and page["blocked_reason"]
    assert out.report.impression.ru.startswith("Заключение не выведено") and out.report.impression.uz and out.report.impression.en
    assert "не выделено" not in text and "картина отклонений" not in text and "Указаны седативные препараты" in text
    score = out.result_json["record_score"]
    assert score is None or score["withheld"] == why
