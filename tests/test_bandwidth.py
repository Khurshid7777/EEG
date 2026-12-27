"""What the recording device has cut (increment 169): read from the signal, not from the file header."""
import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from neurolens.layer1_ingest.bandwidth import band_passport

FS = 256.0


def eeg_like(seconds=120, fs=FS, seed=0):
    """Noise with a spectrum falling like 1/f^2, the usual shape of a wide-band EEG."""
    n = int(seconds * fs)
    f = np.fft.rfftfreq(n, 1 / fs)
    x = np.fft.rfft(np.random.default_rng(seed).standard_normal((8, n)), axis=1) / np.maximum(f, .25)
    return np.fft.irfft(x, n, axis=1)


def cut(x, order, hz, kind, fs=FS):
    return sosfilt(butter(order, hz, kind, fs=fs, output="sos"), x, axis=1)


def test_a_wide_band_recording_has_nothing_to_report():
    got = band_passport(eeg_like(), FS)
    assert got["checked"] and got["flags"] == []


@pytest.mark.parametrize("order,hz,kind,flag", [(1, 1.6, "highpass", "slow_weak"), (2, 5.0, "highpass", "delta_cut"),
                                                (4, 30.0, "lowpass", "fast_weak"), (4, 15.0, "lowpass", "beta_cut")])
def test_each_cut_is_recognised(order, hz, kind, flag):
    assert flag in band_passport(cut(eeg_like(), order, hz, kind), FS)["flags"]


def test_a_strong_cut_is_not_called_more_than_it_is():
    got = band_passport(cut(eeg_like(), 1, 1.6, "highpass"), FS)["flags"]
    assert "delta_cut" not in got and "beta_cut" not in got


def test_a_dead_or_short_recording_is_not_judged():
    assert not band_passport(np.zeros((8, int(60 * FS))), FS)["checked"]
    assert not band_passport(eeg_like(10), FS)["checked"]


def test_a_low_sampling_rate_leaves_the_bands_it_cannot_hold():
    got = band_passport(eeg_like(fs=64.0), 64.0)
    assert got["checked"] and "fast_weak" not in got["flags"] and got["values"]["fast_weak"] is None
