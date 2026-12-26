"""Peaks of averaged evoked curves (increment 164): made-up curves with a known peak, noise, a missing answer."""
import numpy as np

from neurolens.layer3_features.evoked import clean, peak, twice

T = np.arange(-50, 100, .1)


def curve(at, size=3.0, width=1.0):
    return -size * np.exp(-((T - at) / width) ** 2 / 2)


def noise(seed, size):
    return size * clean(np.random.default_rng(seed).standard_normal(len(T)), 1e4, 30, 500)


def test_peak_is_found_where_it_is_and_the_edge_of_the_window_is_no_peak():
    assert abs(peak(curve(19.6), T, 16, 24)[0] - 19.6) < .11
    assert peak(-T, T, 16, 24) is None and peak(np.zeros(len(T)), T, 16, 24) is None


def test_sign():
    assert abs(peak(-curve(20), T, 16, 24, sign=1)[0] - 20) < .11 and peak(-curve(20, width=3), T, 18, 22, sign=-1) is None


def test_trusted_only_when_both_halves_show_it():
    a, b = curve(19.5) + noise(1, .3), curve(19.6) + noise(2, .3)
    r = twice((a + b) / 2, np.stack([a, b]), T, 16, 24)
    assert r["trusted"] and abs(r["ms"] - 19.55) < .4
    c = noise(4, 2)
    assert not twice((a + c) / 2, np.stack([a, c]), T, 16, 24)["trusted"]


def test_noise_alone_is_seldom_trusted():
    seen = 0
    for k in range(200):
        a, b = noise(10 + 2 * k, 2), noise(11 + 2 * k, 2)
        seen += twice((a + b) / 2, np.stack([a, b]), T, 16, 24)["trusted"]
    assert seen <= 20
