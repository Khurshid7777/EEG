"""The most important alarm at the top of the live page (increment 166)."""
import json

import numpy as np
import pytest

from neurolens.contracts.alarms import AlarmType
from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.realtime.live import RANK, LiveView, headline


def al(kind, t1, sev="critical", i="a"):
    return {"id": f"{i}{t1}", "type": kind, "severity": sev, "t_start": t1 - 30.0, "t_end": float(t1), "confidence": .9, "channels": [], "message": {"ru": "", "uz": ""}}


def test_a_later_milder_alarm_does_not_hide_the_seizure():
    top = headline([al("seizure", 100), al("seizure", 160), al("periodic_discharges", 400, "warning"), al("burst_suppression", 500)], 520.0)
    assert (top["type"], top["ago_s"], top["n"], top["recent"], top["t0"]) == ("seizure", 360.0, 2, True, 130.0)
    assert [a["type"] for a in top["others"]] == ["burst_suppression", "periodic_discharges"]
    assert headline([al("seizure", 160), al("status_epilepticus", 100)], 200.0)["type"] == "status_epilepticus"


def test_an_old_seizure_gives_way_to_a_fresh_alarm_and_stays_when_there_is_none():
    old = al("seizure", 100)
    assert headline([old, al("periodic_discharges", 900, "warning")], 1000.0)["type"] == "periodic_discharges"
    top = headline([old], 1000.0)
    assert top["type"] == "seizure" and not top["recent"]
    assert headline([], 1000.0) is None


def test_every_kind_of_alarm_has_a_rank_and_a_name_in_both_languages():
    from neurolens.outputs import regional_view

    page = (regional_view.Path(regional_view.__file__).parent / "regional_view.html").read_text(encoding="utf-8")
    names = [p[:p.index("}")] for p in page.split("names:{")[1:]]
    assert len(names) == 2
    for t in AlarmType:
        assert t.value in RANK and all(f"{t.value}:'" in n for n in names), t
    assert headline([al("new_kind", 100), al("periodic_discharges", 110, "warning")], 120.0)["type"] == "new_kind"      # unknown but critical


@pytest.fixture(scope="module")
def live():
    rng, names = np.random.default_rng(0), list(STANDARD_1020)
    v = LiveView(max_s=900.0, min_interval_s=0.0)
    alarms = [al("seizure", 130), al("seizure", 330), al("periodic_discharges", 1000, "warning")]
    for end in range(100, 1101, 100):
        v(8 * rng.standard_normal((19, 12800)), names, 128.0, float(end), [a for a in alarms if a["t_end"] <= end])
    page = v.render(force=True)
    return v, json.JSONDecoder().raw_decode(page[page.index("const V=") + 8:])[0]


def test_page_counts_all_alarms_and_times_the_last_one(live):
    v, d = live
    assert (d["live"]["n_alarms"], d["live"]["n_seizure"]) == (3, 2) == (v.state()["n_alarms"], v.state()["n_seizure"])   # one seizure is older than the memory
    assert d["live"]["top"]["type"] == "periodic_discharges" and d["live"]["top"]["ago_s"] == 100.0


def test_traces_of_the_alarms_and_of_the_newest_moment_are_on_the_page(live):
    raw, dur = live[1]["raw"], live[1]["series"]["duration_s"]
    there = lambda a, b: any(s["t0"] <= a + .1 and s["t0"] + s["n"] / raw["fs"] >= b - .1 for s in raw["segments"])  # noqa: E731
    assert dur == 900.0 and not raw["whole_record"]                                      # too long to hold every trace
    t0 = live[1]["live"]["top"]["t0"]
    assert there(dur - 30, dur) and there(t0 - 10, t0 + 30) and there(100 - 10, 100 + 10)   # the seizure of 300 s is at 100 s of the memory
