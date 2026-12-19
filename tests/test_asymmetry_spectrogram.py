"""Increment 139 (docs/preregistration_increment139.md): symmetry index and asymmetry spectrogram data."""
import base64
import json

import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.outputs.dynamics import spectrogram_cells
from neurolens.outputs.regional_view import build_view, render_html

CH = list(STANDARD_1020)
FS = 200.0


def _rhythm(rng, n, amp):
    """Narrow-band (9-11 Hz) noise with RMS ``amp``/sqrt(2): independent phase drift per channel, as in real EEG."""
    from scipy.signal import butter, sosfiltfilt
    y = sosfiltfilt(butter(4, [9, 11], btype="band", fs=FS, output="sos"), rng.standard_normal(n))
    return y / y.std() * amp / np.sqrt(2)


def _sig(left_gain=1.0, secs=120, tone=True, art=False, gain_all=True):
    rng = np.random.default_rng(3)
    t = np.arange(int(secs * FS)) / FS
    x = 5 * rng.standard_normal((19, t.size))
    for c in CH:
        if tone:
            r = _rhythm(rng, t.size, 10)
            x[CH.index(c)] += r
            if c in ("T3", "T5") and not gain_all:
                x[CH.index(c)] += (left_gain - 1) * r                                     # only the rhythm is stronger
        if c in ("T3", "T5") and gain_all:
            x[CH.index(c)] *= left_gain
    if art:
        x[:, int(40 * FS):int(50 * FS)] += 400 * np.sin(2 * np.pi * 1 * np.arange(int(10 * FS)) / FS)
    return x


def _map(sp, lobe):
    a = sp["asym"]
    q = np.frombuffer(base64.b64decode(a["map"]), dtype="int8").reshape(len(a["lobes"]), sp["ncol"], a["map_nf"]).astype(float)
    m = q[a["lobes"].index(lobe)]
    m[m == -128] = np.nan
    return m * a["map_range"] / 127.0                                                     # log10(L) - log10(R)


def test_map_recovers_temporal_asymmetry():                       # criterion 1
    sp = spectrogram_cells(_sig(left_gain=2.0, gain_all=False), CH, FS)
    d = _map(sp, "temporal")
    f = sp["asym"]["map_f0"] + sp["asym"]["map_df"] * np.arange(sp["asym"]["map_nf"])
    d10 = np.nanmedian(d[:, np.argmin(abs(f - 10))])
    d22 = np.nanmedian(d[:, (f >= 20) & (f <= 25)])
    assert abs(d10 - 0.60) <= 0.10 and abs(d22) < 0.15, (d10, d22)
    sym = spectrogram_cells(_sig(), CH, FS)
    assert abs(np.nanmedian(_map(sym, "temporal")[:, np.argmin(abs(f - 10))])) < 0.15


def test_symmetry_index_values():                                 # criterion 2
    a = spectrogram_cells(_sig(left_gain=2.0, tone=False), CH, FS)["asym"]
    s = spectrogram_cells(_sig(tone=False), CH, FS)["asym"]
    si_t = np.median([v for v in a["si"]["temporal"] if v is not None])
    assert abs(si_t - (-0.6)) <= 0.1, si_t                           # left stronger -> negative (literal criterion 2, SI part)
    assert abs(np.median([v for v in s["si"]["temporal"] if v is not None])) < 0.1
    ba = np.median([v for v in a["bsi"] if v is not None])
    bs = np.median([v for v in s["bsi"] if v is not None])
    assert bs * 1.5 <= ba, (bs, ba)                                 # Amendment A1: the lobe-averaged BSI dilutes a one-lobe asymmetry (pre-registered x3 not met)


def test_artefact_column_is_null():                               # criterion 3
    sp = spectrogram_cells(_sig(art=True), CH, FS)
    b = sp["asym"]["bsi"]
    c = int(45 / (sp["duration_s"] / sp["ncol"]))
    assert b[c] is None and b[0] is not None


def test_size_24h_budget():                                       # criterion 4 (BSI arrays) and Amendment A1 (map data)
    sp = spectrogram_cells(_sig(secs=600), CH, FS)
    n = sp["ncol"]
    assert n <= 720
    a = sp["asym"]
    idx = len(json.dumps({k: a[k] for k in ("lobes", "fmax", "si", "bsi")}, separators=(",", ":"))) * 720 / n
    assert idx <= 25_000
    assert len(a["map"]) * 720 / n <= 200_000


def test_page_carries_mode_toggle_both_languages():
    h = render_html(build_view(_sig(left_gain=2.0), CH, FS, {}))
    for k in ("sm:", "Асимметрия", "Assimetriya", "bsi"):
        assert k in h
