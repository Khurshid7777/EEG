"""Increment 191: the fast epoch features are the same numbers as those of the usual path."""
import numpy as np

from neurolens.contracts.signal import UnifiedSignal
from neurolens.layer3_features.epoch_fast import epoch_arrays
from neurolens.layer3_features.feature_set import compute_features
from neurolens.layer3_features.rhythm_ac import epoch_rhythm


def test_same_numbers():
    names, r = ["Fp1", "F3", "C3", "O1", "O2"], np.random.default_rng(4)
    for fs in (200, 256, 512):
        x = np.cumsum(r.normal(size=(5, 20 * fs + 37)), axis=1) * 0.3 + 20 * np.sin(2 * np.pi * 3 * np.arange(20 * fs + 37) / fs)
        slow, fast = compute_features(UnifiedSignal(signal=x.astype(np.float32), sampling_rate_hz=fs, channel_names=names)), epoch_arrays(x.astype(np.float32), fs)
        for k in ("epoch_rms", "epoch_domfreq", "epoch_band_conc"):
            assert np.allclose(getattr(slow, k), fast[k], rtol=1e-6), k
        for b in slow.epoch_relpow:
            assert np.allclose(slow.epoch_relpow[b], fast["epoch_relpow"][b], atol=1e-9)
        R, rho = epoch_rhythm(x.astype(np.float32), fs, slow.epoch_times), fast["epoch_rho"]
        assert np.array_equal(np.isnan(R[:, 0]), np.isnan(rho[:, 0]))
        ok = ~np.isnan(R[:, 0])
        assert np.allclose(R[ok, 0], rho[ok].max(1)) and np.allclose(R[ok, 1], np.sort(rho[ok], 1)[:, -3:].mean(1))


def test_too_short_a_piece_gives_nothing():
    assert epoch_arrays(np.zeros((3, 100)), 100)["epoch_rms"].shape == (0, 3)
