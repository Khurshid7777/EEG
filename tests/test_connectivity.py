"""Increment 143 (docs/preregistration_increment143.md): cell connectivity matrix, criteria 1-6 and 8."""
import time

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.outputs.connectivity import cell_connectivity

CH = list(STANDARD_1020)
FS = 100.0
BANDS = ["delta", "theta", "alpha", "beta"]


def _noise(secs=600, seed=0, amp=8.0):
    return amp * np.random.default_rng(seed).standard_normal((len(CH), int(secs * FS)))


def _alpha_source(n, seed=5):
    z = np.random.default_rng(seed).standard_normal(n)
    return sosfiltfilt(butter(4, [8, 12], "band", fs=FS, output="sos"), z) * 25


def _pair(c, d):
    r = cell_connectivity(*c)
    cells = [(x["lobe"], x["side"]) for x in r["cells"]]
    return r, cells


def _get(r, metric, band, i, j):
    nc = len(r["cells"])
    iu = list(zip(*np.triu_indices(nc, 1)))
    p = iu.index((min(i, j), max(i, j)))
    nb, npairs = len(r["bands"]), len(iu)
    return r["whole"][(metric * nb + BANDS.index(band)) * npairs + p] / 254


def _couple(x, chans_a, chans_b, shift90):
    src = _alpha_source(x.shape[1])
    other = np.imag(hilbert(src)) if shift90 else src
    for c in chans_a:
        x[CH.index(c)] += src
    for c in chans_b:
        x[CH.index(c)] += other
    return x


def _ij(r, a, b):
    cells = [(c["lobe"], c["side"]) for c in r["cells"]]
    return cells.index(a), cells.index(b)


def test_zero_lag_is_high_msc_low_lagged():                      # criterion 1
    x = _couple(_noise(), ["F3", "F7"], ["O1"], False)
    r = cell_connectivity(x, CH, FS)
    i, j = _ij(r, ("frontal", "L"), ("occipital", "L"))
    assert _get(r, 1, "alpha", i, j) >= 0.6
    assert _get(r, 0, "alpha", i, j) <= 0.15


def test_90_degree_lag_gives_high_lagged_and_selectivity():     # criteria 2 and 4
    x = _couple(_noise(), ["F3", "F7"], ["O1"], True)
    r = cell_connectivity(x, CH, FS)
    i, j = _ij(r, ("frontal", "L"), ("occipital", "L"))
    a, b = _get(r, 0, "alpha", i, j), _get(r, 0, "beta", i, j)
    assert a >= 0.6 and a >= 3 * max(b, 1e-3)


def test_independent_noise_floor_and_window_floor():            # criterion 3
    r = cell_connectivity(_noise(), CH, FS)
    nc = len(r["cells"])
    npairs = nc * (nc - 1) // 2
    w = np.array(r["whole"], float).reshape(2, 4, npairs) / 254
    assert w.mean() <= 0.10
    win = np.frombuffer(__import__("base64").b64decode(r["win"]), np.uint8).reshape(2, r["n_bins"], 4, npairs).astype(float)
    win = win[win != 255] / 254
    assert win.mean() <= 0.30


def test_size_cap_and_speed():                                   # criteria 5 and 8
    t = time.perf_counter()
    r = cell_connectivity(_noise(3600, 1), CH, FS)
    assert time.perf_counter() - t <= 20
    assert len(r["win"]) + len(str(r["whole"])) <= 150_000 and r["n_bins"] <= 240
    r2 = cell_connectivity(_noise(1800, 2)[:, :: 1], CH, FS)
    assert r2["n_bins"] <= 240


def test_artefact_segments_are_excluded():                       # criterion 6
    x = _couple(_noise(), ["F3", "F7"], ["O1"], True)
    base = cell_connectivity(x, CH, FS)
    y = x.copy()
    y[CH.index("Cz"), int(100 * FS):int(130 * FS)] += 300 * np.sin(2 * np.pi * 3 * np.arange(int(30 * FS)) / FS)
    y[CH.index("F3"), int(200 * FS):int(230 * FS)] += 300
    r = cell_connectivity(y, CH, FS)
    assert r["n_seg_whole"] < base["n_seg_whole"]
    d = np.abs(np.array(r["whole"], float) - np.array(base["whole"], float)) / 254
    assert d.max() <= 0.10


def test_too_few_channels_returns_none():
    x = _noise(60)[:6]
    assert cell_connectivity(x, CH[:6], FS) is None


def test_uncoupled_pairs_stay_low_when_one_pair_is_coupled():      # amendment A1 (no CAR leakage)
    x = _couple(_noise(), ["F3", "F7"], ["O1"], True)
    r = cell_connectivity(x, CH, FS)
    nc = len(r["cells"])
    iu = list(zip(*np.triu_indices(nc, 1)))
    ci = _ij(r, ("frontal", "L"), ("occipital", "L"))
    for p, (i, j) in enumerate(iu):
        if (i, j) == tuple(sorted(ci)):
            continue
        v = r["whole"][(0 * 4 + BANDS.index("alpha")) * len(iu) + p] / 254
        assert v <= 0.15, (r["cells"][i], r["cells"][j], v)
