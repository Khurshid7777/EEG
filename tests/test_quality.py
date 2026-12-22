"""Increment 144 (docs/preregistration_increment144.md): recording-quality map, criteria 1-4."""
import json
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.outputs.quality import CODES, quality_map

CH = list(STANDARD_1020)


def _eeg(secs=600, fs=250.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(secs * fs)
    t = np.arange(n) / fs
    lp = butter(2, 30, "low", fs=fs, output="sos")
    x = sosfiltfilt(lp, rng.standard_normal((len(CH), n)), axis=1) * 12
    x += 8 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6, (len(CH), 1)))
    return x, t


def _cells(r, ch, t0, t1):
    ci = r["channels"].index(ch)
    st = np.frombuffer(base64_decode(r["map"]), np.uint8).reshape(len(r["channels"]), r["n_bins"])
    b0, b1 = int(np.ceil(t0 / r["bin_s"])), int(np.floor(t1 / r["bin_s"]))
    return st[ci, b0:b1], st


def base64_decode(s):
    import base64
    return base64.b64decode(s)


def _frac(r, ch, t0, t1, name):
    seg, _ = _cells(r, ch, t0, t1)
    return float(np.mean(seg == CODES.index(name)))


def test_each_fault_is_detected_in_its_cells():                      # criterion 1
    fs = 250.0
    x, t = _eeg(fs=fs)
    rng = np.random.default_rng(9)
    sl = lambda a, b: slice(int(a * fs), int(b * fs))  # noqa: E731
    x[CH.index("Fp1"), sl(100, 200)] = 0.1 * rng.standard_normal(int(100 * fs))                      # flat
    x[CH.index("F3"), sl(100, 200)] = np.nan
    x[CH.index("T3"), sl(100, 200)] += 400 * np.sin(2 * np.pi * 2 * t[sl(100, 200)])                 # artefact
    x[CH.index("C3"), sl(100, 200)] += 5 * np.sin(2 * np.pi * 50 * t[sl(100, 200)])                  # mains
    hf = sosfiltfilt(butter(4, [30, 45], "band", fs=fs, output="sos"), rng.standard_normal(int(100 * fs))) * 25
    x[CH.index("O1"), sl(100, 200)] += hf                                                             # muscle-like
    r = quality_map(x, CH, fs)
    for ch, name in [("Fp1", "flat"), ("F3", "missing"), ("T3", "artefact"), ("C3", "mains"), ("O1", "hf")]:
        assert _frac(r, ch, 100, 200, name) >= 0.95, (ch, name, _frac(r, ch, 100, 200, name))
    assert r["f0"] == 50.0 and r["mains_checked"] and r["hf_checked"]


def test_clean_record_and_neighbours_stay_ok():                      # criterion 2
    x, _ = _eeg(seed=3)
    r = quality_map(x, CH, 250.0)
    assert 1 - r["ok_share"] <= 0.02
    y, t = _eeg(seed=4)
    y[CH.index("C3"), 25000:50000] += 5 * np.sin(2 * np.pi * 50 * t[25000:50000])
    r2 = quality_map(y, CH, 250.0)
    assert _frac(r2, "C4", 100, 200, "ok") >= 0.98 and _frac(r2, "Cz", 100, 200, "ok") >= 0.98


def test_60hz_and_low_fs():                                          # criterion 3
    x, t = _eeg(fs=250.0, seed=5)
    x[CH.index("P3")] += 6 * np.sin(2 * np.pi * 60 * t)
    r = quality_map(x, CH, 250.0)
    assert r["f0"] == 60.0 and _frac(r, "P3", 0, 600, "mains") >= 0.95
    lo, _ = _eeg(fs=100.0, seed=6)
    r2 = quality_map(lo, CH, 100.0)
    assert r2["f0"] is None and not r2["mains_checked"]
    assert CODES.index("mains") not in np.unique(np.frombuffer(base64_decode(r2["map"]), np.uint8))


def test_size_and_speed():                                           # criterion 4
    t0 = time.perf_counter()
    x, _ = _eeg(3600, 100.0, seed=7)
    t1 = time.perf_counter()
    r = quality_map(x, CH, 100.0)
    assert time.perf_counter() - t1 <= 10
    assert len(json.dumps(r)) <= 20_000 and r["n_bins"] <= 240
    assert t1 - t0 >= 0


def test_few_channels_none():
    x, _ = _eeg(60)
    assert quality_map(x[:6], CH[:6], 250.0) is None


# ---- increment 146: adaptive artefact threshold (docs/preregistration_increment146.md) ----
def test_ordinary_record_is_identical_to_fixed_threshold():             # criterion 1 (synthetic)
    from neurolens.outputs.connectivity import cell_connectivity
    x, _ = _eeg(seed=21)
    a, b = quality_map(x, CH, 250.0), quality_map(x, CH, 250.0, adaptive=False)
    assert a["art_thr_uv"] == 200.0 and not a["high_amplitude"] and a["map"] == b["map"]
    assert cell_connectivity(x, CH, 250.0)["whole"] == cell_connectivity(x, CH, 250.0, adaptive=False)["whole"]


def test_high_amplitude_record_ok_and_burst_still_flagged():           # criterion 4
    x = _slow_high(seed=22, gain=9)      # typical 2-s ptp about 300 uV, as in 146
    fs = 250.0
    t = np.arange(int(100 * fs)) / fs
    x[CH.index("C4"), int(100 * fs):int(200 * fs)] += 3000 * np.sin(2 * np.pi * 2 * t)
    r = quality_map(x, CH, fs)
    assert r["high_amplitude"] and r["art_thr_uv"] > 200
    st = np.frombuffer(base64_decode(r["map"]), np.uint8).reshape(len(r["channels"]), r["n_bins"])
    assert _frac(r, "C4", 100, 200, "artefact") >= 0.95
    others = [i for i, c in enumerate(r["channels"]) if c != "C4"]
    assert np.mean(st[others] == 0) >= 0.90
    assert quality_map(x, CH, fs, adaptive=False)["share"]["artefact"][0] > 0.9      # the old rule would flag everything


# ---- increment 147: f0 only when mains is detected (docs/preregistration_increment147.md) ----
def test_no_mains_gives_null_f0_and_50hz_is_found():
    x, _ = _eeg(seed=31)
    r = quality_map(x, CH, 250.0)
    assert r["f0"] is None and r["mains_checked"]
    assert CODES.index("mains") not in np.unique(np.frombuffer(base64_decode(r["map"]), np.uint8))
    y, t = _eeg(seed=32)
    y[CH.index("T4")] += 6 * np.sin(2 * np.pi * 50 * t)
    assert quality_map(y, CH, 250.0)["f0"] == 50.0


def _slow_high(seed, secs=600, fs=250.0, gain=6):
    """High-amplitude background: only slow and alpha activity scaled, broadband part unchanged (increment 148)."""
    rng = np.random.default_rng(seed)
    n = int(secs * fs)
    t = np.arange(n) / fs
    slow = sosfiltfilt(butter(4, 8, "low", fs=fs, output="sos"), rng.standard_normal((len(CH), n)), axis=1) * 12
    x, _ = _eeg(secs, fs, seed)
    return x + gain * (slow + 8 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6, (len(CH), 1))))


def _hf_noise(n, fs, rms, seed):
    z = sosfiltfilt(butter(4, [30, 45], "band", fs=fs, output="sos"), np.random.default_rng(seed).standard_normal(n))
    return z * rms / z.std()


def test_hf_absolute_rule():                                          # increment 148, criterion 1
    fs = 250.0
    rng = np.random.default_rng(41)
    n = int(600 * fs)
    x = sosfiltfilt(butter(4, 20, "low", fs=fs, output="sos"), rng.standard_normal((len(CH), n)), axis=1) * 12   # no alpha
    assert quality_map(x, CH, fs)["share"]["hf"] == [0.0] * len(CH)
    y = _slow_high(seed=42)
    a, b = int(100 * fs), int(200 * fs)
    y[CH.index("O1"), a:b] += _hf_noise(b - a, fs, 8.0, 1)
    y[CH.index("P3"), a:b] += _hf_noise(b - a, fs, 2.5, 2)
    r = quality_map(y, CH, fs)
    assert _frac(r, "O1", 100, 200, "hf") >= 0.95
    assert _frac(r, "P3", 100, 200, "hf") <= 0.02
    st = np.frombuffer(base64_decode(r["map"]), np.uint8).reshape(len(r["channels"]), r["n_bins"])
    others = [i for i, c in enumerate(r["channels"]) if c != "O1"]
    assert np.mean(st[others] == CODES.index("hf")) <= 0.02
