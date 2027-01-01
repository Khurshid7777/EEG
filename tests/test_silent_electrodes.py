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
