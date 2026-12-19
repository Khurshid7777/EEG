"""Increment 138 (docs/preregistration_increment138.md): amplitude lane accuracy and alarm navigator."""
import json

import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020, regional_series
from neurolens.outputs.dynamics import amplitude_lane
from neurolens.outputs.regional_view import build_view, render_html

CH = list(STANDARD_1020)
FS = 200.0


def _sine(f, a, secs=120):
    t = np.arange(int(secs * FS)) / FS
    return np.tile(a * np.sin(2 * np.pi * f * t), (19, 1)) + 0.5 * np.random.default_rng(0).standard_normal((19, t.size))


def _hi(x):
    s = regional_series(x, CH, FS)
    a = amplitude_lane(x, CH, FS, s)
    return float(np.median([v for v in a["hi"] if v is not None])), a


def test_amplitude_accuracy_and_ratio():                         # criterion 1
    h50, _ = _hi(_sine(10, 50))
    h20, _ = _hi(_sine(10, 20))
    assert 25.0 <= h50 <= 50.0
    assert 2.25 <= h50 / h20 <= 2.75


def test_out_of_band_rejected():                                 # criterion 2
    h10, _ = _hi(_sine(10, 50))
    h40, _ = _hi(_sine(40, 50))
    assert h40 < 0.1 * h10


def test_artefact_window_is_null():                              # criterion 3
    x = _sine(10, 20, 120)
    x[:, int(40 * FS):int(50 * FS)] += 400 * np.sin(2 * np.pi * 1 * np.arange(int(10 * FS)) / FS)
    s = regional_series(x, CH, FS)
    a = amplitude_lane(x, CH, FS, s)
    w = int(45 // s["win_s"])
    assert a["hi"][w] is None and a["hi"][0] is not None


def test_size_budget_24h():                                      # criterion 4
    x = _sine(10, 20, 600)
    s = regional_series(x, CH, FS, max_windows=720)
    a = amplitude_lane(x, CH, FS, s)
    assert len(a["hi"]) <= 720
    assert len(json.dumps(a, separators=(",", ":"))) <= 60_000


def test_page_has_lane_and_navigator_both_languages():
    x = _sine(10, 20, 120)
    mon = {"alarms": [{"id": "a", "type": "seizure", "severity": "critical", "t_start": 60.0, "t_end": 70.0, "confidence": 0.9,
                       "channels": ["T3"], "message": {"ru": "r", "uz": "u"}, "is_critical_finding": True}], "alarms_per_hour": 1.0,
           "false_alarm_budget_per_hour": 10.0, "within_budget": True}
    v = build_view(x, CH, FS, {}, monitor=mon)
    assert v["amp"] and len(v["amp"]["hi"]) == v["series"]["n_windows"]
    h = render_html(v)
    for k in ("alcard", "goAlarm", "aEEG-simon, mkV", "аЭЭГ, мкВ"):
        assert k in h
