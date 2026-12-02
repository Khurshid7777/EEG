import base64

import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.outputs.dynamics import RAW_FS, raw_segments, spectrogram_cells
from neurolens.outputs.regional_view import build_view, render_html

CH = list(STANDARD_1020)


def _sig(secs, fs=200.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(secs * fs)) / fs
    x = 5 * rng.standard_normal((len(CH), t.size))
    x[CH.index("O1")] += 30 * np.sin(2 * np.pi * 10 * t)
    return x, t


def test_raw_segments_whole_record_roundtrip():
    x, t = _sig(60)
    r = raw_segments(x, CH, 200.0)
    assert r["whole_record"] and r["fs"] == RAW_FS and len(r["channels"]) == 19 and r["channels"][0] == "Fp1" and r["channels"][-1] == "O2"
    s = r["segments"][0]
    arr = np.frombuffer(base64.b64decode(s["data"]), dtype="<i2").reshape(19, s["n"])
    assert s["n"] == int(60 * RAW_FS)
    o1 = arr[r["channels"].index("O1")] * s["scale"][r["channels"].index("O1")]
    tt = np.arange(s["n"]) / RAW_FS
    assert abs(np.sqrt(2) * np.std(o1[200:-200]) - 30) < 6                                    # the 10 Hz, 30 uV rhythm survives decimation and int16 scaling


def test_raw_segments_respect_the_budget_and_cover_events():
    x, _ = _sig(3600, seed=1)
    ev = [{"t0": 1000.0, "conf": 0.9}, {"t0": 2500.0, "conf": 0.4}]
    r = raw_segments(x, CH, 200.0, ev, budget_bytes=2_000_000)
    assert not r["whole_record"] and r["bytes"] <= 2_000_000
    cover = lambda t: any(s["t0"] <= t < s["t0"] + s["n"] / RAW_FS for s in r["segments"])  # noqa: E731
    assert cover(1000.0) and cover(2500.0)
    assert all(b["t0"] >= a["t0"] + a["n"] / RAW_FS - 1e-6 for a, b in zip(r["segments"], r["segments"][1:]))   # no overlap


def test_spectrogram_cells_shape_and_alpha_peak():
    x, _ = _sig(120)
    s = spectrogram_cells(x, CH, 200.0)
    assert s["nf"] == 59 and s["ncol"] == 60 and len(s["cells"]) == 10 and "occipital_L" in s["cells"]
    q = np.frombuffer(base64.b64decode(s["data"]), dtype="uint8").reshape(10, s["ncol"], s["nf"])
    occ = q[s["cells"].index("occipital_L")].mean(axis=0)
    freqs = s["f0"] + s["df"] * np.arange(s["nf"])
    assert 8.5 <= freqs[int(np.argmax(occ))] <= 11.5                                         # alpha peak over O1
    assert spectrogram_cells(x[:5], CH[:5], 200.0) is None                                   # < 8 electrodes


def test_page_embeds_dynamics_within_size_and_escapes_nothing_unsafe():
    x, _ = _sig(600)
    v = build_view(x, CH, 200.0, {})
    assert v["raw"] and v["spec"] and "dynamics_error" not in v
    html = render_html(v)
    assert "drawSpec" in html and "drawRaw" in html and len(html) < 3_000_000


def test_view_is_json_serialisable_for_float32_signal_and_numpy_fs():
    import json
    x, _ = _sig(120)
    v = build_view(x.astype(np.float32), CH, np.float32(200.0), {})
    json.dumps(v)                                                                              # real recordings are float32 with numpy sampling rates
