"""Heart rate from the ECG channel (increment 163): made-up beats with a known rate, noise, gaps and a rise."""
import numpy as np
import pytest

from neurolens.layer3_features import heart_rate as H

FS = 250.0


def ecg(bpm, seconds=None, noise=.02, sign=1, seed=0):
    """bpm: a number or a function of time -> (signal, times of the beats)."""
    f = bpm if callable(bpm) else (lambda t: bpm)
    t, at = .4, []
    while t < seconds - .4:
        at.append(t)
        t += 60 / f(t)
    x, tt = np.zeros(int(seconds * FS)), np.arange(int(seconds * FS)) / FS
    for b in at:
        for shift, size, width in ((-.16, .1, .03), (-.025, -.12, .009), (0, 1, .011), (.03, -.2, .01), (.25, .3, .05)):
            m = slice(max(0, int((b + shift - .3) * FS)), int((b + shift + .3) * FS))
            x[m] += size * np.exp(-((tt[m] - b - shift) / width) ** 2 / 2)
    return sign * 1000 * (x + noise * np.random.default_rng(seed).standard_normal(len(x))), np.asarray(at)


@pytest.mark.parametrize("bpm", [40, 72, 130, 190])
@pytest.mark.parametrize("sign", [1, -1])
def test_rate_of_even_beats(bpm, sign):
    x, at = ecg(bpm, 60, sign=sign)
    tr = H.rate(x, FS)
    assert np.isfinite(tr["bpm"]).all() and np.abs(tr["bpm"] - bpm).max() < 2.5
    found = H.beats(x, FS)
    assert abs(len(found) - len(at)) <= 1


def test_noise_flat_line_and_short_piece_give_no_number():
    x = np.random.default_rng(1).standard_normal(int(120 * FS)) * 50
    assert np.isfinite(H.rate(x, FS)["bpm"]).mean() < .1
    assert not np.isfinite(H.rate(np.zeros(int(60 * FS)), FS)["bpm"]).any()
    assert len(H.rate(x[:500], FS)["t"]) == 0


def test_one_knock_does_not_hide_the_beats_around():
    x, _ = ecg(70, 120)
    x[int(60 * FS):int(60.2 * FS)] += 30000
    v = H.rate(x, FS)["bpm"]
    assert np.isfinite(v).mean() > .8 and np.nanmax(np.abs(v - 70)) < 5


def test_an_extra_beat_adds_no_more_than_one_beat():
    x, at = ecg(60, 60)
    early, _ = ecg(60, 60, noise=0)
    k = int((at[30] - .45) * FS)
    x[k - 20:k + 20] += early[int(at[5] * FS) - 20:int(at[5] * FS) + 20]
    v = H.rate(x, FS)["bpm"]
    assert np.isfinite(v).all() and np.abs(v - 60).max() < 7


def test_rise_steady_and_unreadable():
    x, _ = ecg(lambda t: 70 if t < 300 else 115 if t < 360 else 75, 600)
    tr = H.rate(x, FS)
    assert H.rise(tr, 300, 350)["state"] == "rise" and H.rise(tr, 150, 200)["state"] == "steady"
    r = H.rise(tr, 300, 350)
    assert abs(r["before"] - 70) < 3 and abs(r["peak"] - 115) < 4
    assert H.rise(tr, 20, 60)["state"] == "unreadable"                        # no "before"
    hidden = {**tr, "bpm": np.where((tr["t"] > 295) & (tr["t"] < 345), np.nan, tr["bpm"])}
    assert H.rise(hidden, 300, 350)["state"] in ("rise", "unreadable")        # never "steady" when the seizure itself is hidden
    gone = {**tr, "bpm": np.where(tr["t"] > 145, np.nan, tr["bpm"])}
    assert H.rise(gone, 150, 200)["state"] == "unreadable"


def test_a_rise_below_twenty_is_steady():
    x, _ = ecg(lambda t: 70 if t < 300 else 85, 500)
    assert H.rise(H.rate(x, FS), 300, 350)["state"] == "steady"


def test_lane_of_a_long_record_is_short_and_needs_an_ecg_channel():
    x, _ = ecg(80, 5000)
    d = H.lane(np.stack([x, x]), ["C3", "EKG"], FS, [(1000, 1030, "ictal_ml")])
    assert len(d["lo"]) == len(d["hi"]) <= H.MAX_BINS and d["median"] in range(78, 83) and d["marks"][0]["state"] == "steady"
    assert H.lane(np.stack([x]), ["C3"], FS) is None


def test_viewer_gets_the_lane_only_with_an_ecg_channel():
    from neurolens.layer3_features.regional import STANDARD_1020
    from neurolens.outputs.regional_view import build_view, render_html

    x, _ = ecg(75, 120)
    eeg = 20 * np.random.default_rng(3).standard_normal((19, len(x)))
    ch, res = list(STANDARD_1020), {"events": []}
    v = build_view(np.vstack([eeg, x]), ch + ["ECG"], FS, res)
    assert 73 <= v["heart"]["median"] <= 77 and "heart_error" not in v
    assert "Пульс, уд/мин" in render_html(v) and "Puls, zarba/daq" in render_html(v)
    assert build_view(eeg, ch, FS, res)["heart"] is None
