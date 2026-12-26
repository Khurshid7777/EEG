"""Heart rate on the page of a running monitor (increment 165)."""
import json

import numpy as np
import pytest

from neurolens.layer3_features import heart_rate as H
from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.realtime.live import LiveView

FS = 200.0


def track(*parts, end):
    """Rate by stretches: (from second, beats per minute)."""
    t = np.arange(5.0, end - 4, 5.0)
    v = np.full(len(t), 70.0)
    for a, bpm in parts:
        v[t >= a] = bpm
    return {"t": t, "bpm": v}


def test_not_a_word_about_no_rise_before_it_is_known():
    tr = track(end=430)
    assert [H.at_alarms(track(end=e), [(300, 330)], e)[0]["state"] for e in (330, 360, 390, 395)] == ["pending", "pending", "pending", "steady"]
    assert H.at_alarms(tr, [(300, 330)])[0]["state"] == "steady"                 # a recording that is over


def test_a_rise_is_told_at_once_and_its_peak_may_still_grow():
    a = H.at_alarms(track((310, 100), end=330), [(300, 330)], 330)[0]
    b = H.at_alarms(track((310, 100), (350, 130), end=400), [(300, 330)], 400)[0]
    assert (a["state"], a["peak"], a["final"]) == ("rise", 100, False) and (b["state"], b["peak"], b["final"]) == ("rise", 130, True)


def test_reminders_of_a_long_seizure_keep_the_rate_before_it():
    tr, alarms = track((300, 120), end=900), [(t, t + 30.0) for t in range(300, 600, 60)]
    assert [(r["state"], r["before"]) for r in H.at_alarms(tr, alarms)] == [("rise", 70)] * 5
    assert H.rise(tr, *alarms[-1])["state"] == "steady"                          # what the page would say without the rule
    assert H.at_alarms(tr, alarms[::-1]) == H.at_alarms(tr, alarms)[::-1]


def test_nothing_to_compare_with():
    tr = track((300, 120), end=1500)
    assert H.at_alarms(tr, [(40, 70)])[0]["state"] == "no_before"                # the monitor has just been switched on
    r = H.at_alarms(tr, [(t, t + 30.0) for t in range(300, 1200, 60)])
    assert [q["state"] for q in r][:11] == ["rise"] * 11 and {q["state"] for q in r[11:]} == {"no_before"}
    assert H.at_alarms(tr, [(300, 330), (700, 730)])[1]["state"] == "steady"     # far apart: an alarm of its own


def ecg(bpm, rng):
    t, at = np.arange(len(bpm)) / FS, np.flatnonzero(np.diff(np.floor(np.cumsum(bpm) / 60 / FS)) > 0) / FS
    x = 3 * rng.standard_normal(len(t))
    for b in at:
        k = slice(max(0, int((b - .1) * FS)), int((b + .1) * FS))
        x[k] += 800 * np.exp(-.5 * ((t[k] - b) / .012) ** 2)
    return x


def data(page):
    return json.JSONDecoder().raw_decode(page[page.index("const V=") + 8:])[0]


@pytest.fixture(scope="module")
def pages():
    """Eight minutes; the heart jumps from 72 to 115 at 300 s, an alarm is raised at 330 s; the page remembers four minutes."""
    rng, names, n = np.random.default_rng(0), list(STANDARD_1020) + ["ECG"], int(480 * FS)
    x = 8 * rng.standard_normal((len(names), n))
    x[-1] = ecg(np.where((np.arange(n) / FS > 300) & (np.arange(n) / FS < 380), 115.0, 72.0), rng)
    live, alarm, out = LiveView(max_s=240.0, min_interval_s=0.0), {"id": "alarm-0000", "type": "seizure", "severity": "critical", "t_start": 300.0,
                                                                  "t_end": 330.0, "confidence": .9, "channels": [], "message": {"ru": "", "uz": ""}}, {}
    for end in range(5, 481, 5):
        live(x[:, int((end - 5) * FS):int(end * FS)], names, FS, float(end), [alarm] if end >= 330 else [])
        if end in (270, 330, 400, 480):
            out[end] = data(live.render(force=True))
    return out


def test_the_page_shows_the_rate_now(pages):
    assert abs(pages[270]["heart"]["now"] - 72) <= 2 and abs(pages[330]["heart"]["now"] - 115) <= 3 and pages[330]["live"]["at"] > 1e9


def test_the_answer_at_the_alarm_outlives_the_memory_of_the_page(pages):
    seen = [pages[e]["monitor"]["alarms"][0]["heart"] for e in (330, 400, 480)]
    assert [s["state"] for s in seen] == ["rise"] * 3 and abs(seen[0]["before"] - 72) <= 2 and seen[1] == seen[2]
    assert pages[480]["live"]["offset_s"] == 240.0                               # the rate before the alarm (180-270 s) is partly gone by now


def test_without_an_ecg_there_is_no_heart(pages):
    live = LiveView(min_interval_s=0.0)
    live(8 * np.random.default_rng(1).standard_normal((19, 6000)), list(STANDARD_1020), FS, 30.0, [])
    assert data(live.render(force=True))["heart"] is None
