"""Increment 189: one page for the hand-over of a monitored patient: alarms as episodes, when the signal could not be relied on, what changed."""
import datetime as dt
import urllib.request

import numpy as np

from neurolens.realtime.shift import ShiftLog, episodes, render_shift

FS = 100
NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "ECG"]


def alarm(t, kind="seizure", i=0, **kw):
    return {"id": f"a{i}_{t}", "type": kind, "severity": "critical", "message": {"ru": "судорожная активность", "uz": "x"}, "t_start": float(t), "t_end": t + 30.0, "channels": ["C3"], "confidence": 0.2, **kw}


def feed(log, minutes, alarms=(), amp=lambda t: 10.0, spoil=None, hz=10.0, skip=()):
    rng = np.random.default_rng(1)
    for a in range(0, minutes * 60, 5):
        if any(s <= a < e for s, e in skip):
            continue
        t = a + np.arange(5 * FS) / FS
        x = amp(a) * (np.sin(2 * np.pi * hz * t + np.arange(len(NAMES))[:, None]) + 0.2 * rng.normal(size=(len(NAMES), len(t))))
        if spoil:
            spoil(a, x)
        log(x, NAMES, FS, a + 5.0, [q for q in alarms if q["t_end"] <= a + 5])


def test_reminders_of_one_seizure_are_one_episode():
    ep = episodes([alarm(100), alarm(165), alarm(230), alarm(900), alarm(170, "status_epilepticus")])
    assert [(e["type"], e["t0"], e["t1"], e["n"]) for e in ep] == [("seizure", 100, 260, 3), ("status_epilepticus", 170, 200, 1), ("seizure", 900, 930, 1)]


def test_a_long_reminder_period_is_respected():
    ep = episodes([alarm(0, "periodic_discharges"), alarm(1810, "periodic_discharges"), alarm(9000, "periodic_discharges")])
    assert [e["n"] for e in ep] == [2, 1]


def test_an_electrode_that_fell_off_and_came_back_is_counted_only_for_that_time():
    log = ShiftLog()
    feed(log, 10, spoil=lambda a, x: x.__setitem__(4, 0.0) if 120 <= a < 240 else None)
    s = log.summary()
    assert s["electrodes"] == [("C3", 120)] and s["bad_s"] == 0 and s["watched_s"] == 600


def test_when_half_of_the_electrodes_are_off_or_data_are_missing_the_time_is_not_reliable():
    log = ShiftLog()
    feed(log, 10, spoil=lambda a, x: x.__setitem__(slice(0, 6), 0.0) if 60 <= a < 120 else None, skip=[(300, 420)])
    s = log.summary()
    assert s["bad_s"] == 60 and s["missing_s"] == 120 and s["watched_s"] == 480


def test_not_a_number_does_not_break_the_page():
    log = ShiftLog()
    feed(log, 3, spoil=lambda a, x: x.__setitem__(slice(None), np.nan) if a == 60 else None)
    assert log.summary()["bad_s"] == 10 and "nan" not in log.page().lower()


def test_the_change_of_amplitude_and_slow_waves_is_measured_on_good_signal_only():
    log = ShiftLog()
    feed(log, 130, amp=lambda t: 10.0 if t < 3900 else 5.0, spoil=lambda a, x: x.__setitem__(slice(None), x * 1000) if a < 600 else None)
    c = log.summary()["change"]
    assert abs(c["amp"][1] / c["amp"][0] - 0.5) < 0.05 and max(c["slow"]) < 0.2
    slow = ShiftLog()
    feed(slow, 3, hz=2.0)
    assert slow.summary()["change"] is None and min(m["slow"] for m in slow.minutes.values()) > 0.8       # too short to compare


def test_only_the_last_hours_are_shown():
    log = ShiftLog()
    feed(log, 180, alarms=[alarm(100), alarm(9000)])
    s = log.summary(hours=1)
    assert s["t0"] == 7200 and s["t1"] == 10800 and s["watched_s"] == 3600 and [e["t0"] for e in s["episodes"]] == [9000]


def test_the_page_tells_the_time_of_day_when_it_is_known():
    log = ShiftLog(start=dt.datetime(2026, 12, 30, 20, 0))
    feed(log, 12, alarms=[alarm(600)])
    assert "20:10" in log.page() and "от начала" not in log.page()
    other = ShiftLog()
    feed(other, 12, alarms=[alarm(600)])
    assert "0:10" in other.page() and "от начала" in other.page()


def test_the_length_of_the_window_is_not_told_as_the_length_of_a_seizure():
    log = ShiftLog()
    feed(log, 20, alarms=[alarm(300), alarm(800), alarm(865), alarm(930)])
    page = log.page()
    assert "Возможный приступ, 30 с" not in page and "тревога повторялась 3 мин" in page


def test_the_page_keeps_its_promises():
    log = ShiftLog()
    feed(log, 12, alarms=[alarm(600, message={"ru": "<b>x</b>", "uz": ""}, fragment_path="/home/x/fragments/frag 1.png")])
    page = log.page()
    assert "не значит" in page and "<b>x</b>" not in page
    assert "http://" not in page and "https://" not in page and "/home/x" not in page
    assert 'href="fragments/frag%201.png"' in page
    assert "fragments/" not in log.page(links=False)                      # the live server does not give out files
    quiet = ShiftLog()
    feed(quiet, 3)
    assert "Тревог не было" in quiet.page() and "не значит" in quiet.page()
    assert "Данных ещё нет" in ShiftLog().page()


def test_it_is_written_to_the_folder_while_the_monitor_runs(tmp_path):
    log = ShiftLog(save_to=tmp_path / "shift.html", every_s=300)
    feed(log, 4)
    assert not (tmp_path / "shift.html").exists()
    feed2 = tmp_path / "shift.html"
    x = np.random.default_rng(0).normal(size=(len(NAMES), 500))
    for a in range(240, 305, 5):
        log(x, NAMES, FS, a + 5.0, [])
    assert feed2.exists()


def test_the_live_server_shows_it():
    from neurolens.realtime.live import LiveView, serve

    live = LiveView()
    live.shift = ShiftLog()
    feed(live.shift, 3)
    srv = serve(live, port=0)
    try:
        body = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/shift?hours=8", timeout=10).read().decode()
    finally:
        srv.shutdown()
    assert "Сводка за смену" in body


def test_a_failure_of_the_log_does_not_stop_the_monitor():
    log = ShiftLog()
    log(np.zeros((2, 5)), ["C3"], 0, 5.0, [])                    # nonsense: names and data do not agree, no sampling rate
    assert log.error
    assert render_shift(log.summary())


def test_the_unfinished_last_seconds_are_not_missing_data():
    log = ShiftLog()
    feed(log, 3)
    log(np.random.default_rng(0).normal(size=(len(NAMES), 8 * FS)), NAMES, FS, 188.0, [])
    assert log.summary()["missing_s"] == 0 and "ненадёжен <" not in log.page() and "данных не было" not in log.page()
