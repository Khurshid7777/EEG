"""Increment 222: what can be done with an electrode that gave no signal."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_silent_methods import fill_silent, leave_out  # noqa: E402

from neurolens.contracts.signal import UnifiedSignal  # noqa: E402
from neurolens.layer1_ingest.file_check import STANDARD_1020  # noqa: E402


def sig():
    x = np.arange(19, dtype=float)[:, None] * np.ones((19, 400))
    return UnifiedSignal(signal=x.astype(np.float32), sampling_rate_hz=200, channel_names=list(STANDARD_1020))


def test_left_out_channels_are_gone_and_the_rest_is_untouched():
    a, b = sig(), leave_out(sig(), ["F3", "Cz"])
    assert len(b.channel_names) == 17 and "F3" not in b.channel_names and b.signal.shape == (17, 400)
    for n in b.channel_names:
        assert np.array_equal(b.signal[b.channel_names.index(n)], a.signal[a.channel_names.index(n)])


def test_filled_channel_is_the_mean_of_three_nearest_living_ones():
    a = sig()
    b = fill_silent(a, ["C3", "P3"])
    near = np.asarray(b.signal)[b.channel_names.index("C3"), 0]
    living = {n: float(a.signal[a.channel_names.index(n), 0]) for n in a.channel_names if n not in ("C3", "P3")}
    from itertools import combinations

    assert any(np.isclose(near, np.mean([living[c] for c in t])) and set(t) <= {"F3", "Cz", "T3", "T5", "Pz", "O1", "Fz"} for t in combinations(living, 3))
    assert b.channel_names == a.channel_names and np.array_equal(b.signal[b.channel_names.index("F4")], a.signal[a.channel_names.index("F4")])


def test_nothing_silent_changes_nothing():
    a = sig()
    assert leave_out(a, []) is a and fill_silent(a, []) is a


# ---- accepted in increment 223: from eight to eleven silent electrodes are left out
def run(kind_silent):
    from neurolens.contracts.signal import PatientInfo
    from neurolens.pipeline import Pipeline
    from test_device_exports import eeg

    x = eeg()
    x = x + 25 * np.sin(2 * np.pi * 9.5 * np.arange(x.shape[1]) / 200 + np.linspace(0, 1, len(x))[:, None])
    x[[list(STANDARD_1020).index(c) for c in kind_silent]] = 0
    return Pipeline(provider_pref="deterministic").analyze_signal(UnifiedSignal(signal=x.astype(np.float32), sampling_rate_hz=200, channel_names=list(STANDARD_1020), patient=PatientInfo(age_years=40)))


def test_only_from_eight_to_eleven_silent_electrodes_are_left_out(configs, tmp_path):
    from neurolens.layer6_interpret.protocol import render_protocol
    from neurolens.outputs.case_dictionary import load_dictionary
    from neurolens.outputs.case_model import build_case
    from neurolens.pipeline import Pipeline

    names = list(STANDARD_1020)
    for n, used in ((0, 19), (7, 19), (8, 11), (11, 8), (12, 19)):
        out = run(names[:n])
        r = out.result_json
        assert len(r["electrodes"]["silent"]) == n and len(out.signal.channel_names) == used, n
        assert r["electrodes"]["left_out"] == (8 <= n <= 11) and len(r["quality_map"]["channels"]) == 19
        said = render_protocol(out.report)
        assert ("в расчёт не взяты" in said) == (8 <= n <= 11)
        case = build_case(r, load_dictionary(), configs.thresholds)
        if n == 12:
            assert case["verdict"] is None, "seven electrodes give no conclusion"
        if n == 8:
            paths = Pipeline(provider_pref="deterministic").save_outputs(out, tmp_path)
            assert {"case", "regional_view", "pdf", "curves"} <= set(paths) and not list(tmp_path.glob("*error*"))
            assert '"poor": true' in paths["case"].read_text(encoding="utf-8")
