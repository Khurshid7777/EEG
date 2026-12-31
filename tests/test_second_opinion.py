"""Increment 192: the new model writes its opinion silently next to the present one; the doctor's answers are kept in a file."""
import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from neurolens.realtime.live import LiveView, serve
from neurolens.realtime.monitor import RealtimeMonitor
from neurolens.realtime.second_opinion import SecondOpinion
from neurolens.realtime.shift import ShiftLog
from neurolens.realtime.stream import Chunk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "T3", "T4"]


class Source:
    sampling_rate_hz, channel_names, reference, source_name = 200, NAMES, "average", "x"

    def __init__(self, seconds=150):
        t, r = np.arange(seconds * 200) / 200, np.random.default_rng(3)
        x = 10 * np.sin(2 * np.pi * 10 * t + np.arange(len(NAMES))[:, None]) + 5 * r.normal(size=(len(NAMES), len(t)))
        x[:, 90 * 200:130 * 200] += 90 * np.sign(np.sin(2 * np.pi * 3 * t[90 * 200:130 * 200]))
        x[0] += 30 * r.normal(size=len(t))
        self.x = x

    def chunks(self):
        for a in range(0, self.x.shape[1], 1000):
            yield Chunk(self.x[:, a:a + 1000], a / 200)


def alarms(s):
    return [(a.type, a.t_start, a.confidence, a.severity) for a in s.alarms]


def test_the_opinion_is_written_and_the_alarms_do_not_change(tmp_path):
    plain = RealtimeMonitor().run(Source())
    mon = RealtimeMonitor()
    mon.second = SecondOpinion(mon.cfg, tmp_path / "opinion_k.csv")
    said = mon.run(Source())
    assert alarms(said) == alarms(plain) and mon.second.error is None
    rows = list(csv.DictReader(open(tmp_path / "opinion_k.csv")))
    assert [float(r["t_s"]) for r in rows] == [float(t) for t in range(1, 1 + len(rows))] and len(rows) > 140
    assert all(0 <= float(r[k]) <= 1 for r in rows for k in ("present", "second"))
    assert np.allclose([float(r["present"]) for r in rows], list(mon._ml.trace_p)[:len(rows)], atol=1e-3)
    assert "opinion" not in said.model_dump_json() and "second" not in said.model_dump_json()


def test_the_opinion_does_not_use_the_distorted_edge_of_the_window(tmp_path):
    """The filter distorts the last seconds of a 30-s window; the model was trained on an undistorted signal and waits 5 s."""
    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer2_preprocess.reref import rereference
    from neurolens.layer3_features.epoch_fast import epoch_arrays

    mon, src = RealtimeMonitor(), Source()
    mon.second = SecondOpinion(mon.cfg, tmp_path / "o.csv")
    got, push = [], mon.second._feat.push
    mon.second._feat.push = lambda rms, *a: (got.append(rms), push(rms, *a))[1]
    mon.run(src)
    whole = rereference(apply_filters(UnifiedSignal(signal=src.x.astype(np.float32), sampling_rate_hz=200, channel_names=NAMES), mon.cfg.filters), "average")
    a, b = np.vstack(got), epoch_arrays(whole.signal, 200)["epoch_rms"]
    assert len(a) > 140 and np.median(np.abs(a / b[:len(a)] - 1)) < 0.01 and np.quantile(np.abs(a[5:] / b[5:len(a)] - 1), 0.95) < 0.02


def test_a_failure_of_the_opinion_does_not_touch_the_alarms(tmp_path):
    plain, mon = RealtimeMonitor().run(Source(100)), RealtimeMonitor()
    mon.second = SecondOpinion(mon.cfg, tmp_path / "no" / "such" / "folder" / "x.csv")
    mon.second.model = None
    assert alarms(mon.run(Source(100))) == alarms(plain) and mon.second.error


def al(t, i=0):
    return {"id": f"alarm-{i:04d}", "type": "seizure", "severity": "critical", "message": {"ru": "", "uz": ""}, "t_start": float(t), "t_end": t + 30.0}


def shift(tmp_path):
    log = ShiftLog(answers_to=tmp_path)
    r = np.random.default_rng(0)
    for a in range(0, 200, 5):
        log(10 * r.normal(size=(8, 500)), NAMES[:8], 100, a + 5.0, [al(20)])
    return log


def test_an_answer_goes_to_the_file_and_comes_back_on_the_page(tmp_path):
    log = shift(tmp_path)
    log.answer({"id": "alarm-0000", "value": "yes"})
    log.answer({"id": "alarm-0000", "value": "no"})
    rows = [json.loads(x) for x in (tmp_path / f"answers_{log.key}.jsonl").read_text().splitlines()]
    assert [r["value"] for r in rows] == ["yes", "no"] and rows[0]["type"] == "seizure" and rows[0]["t0"] == 20 and rows[0]["session"] == log.key
    assert set(rows[0]) == {"session", "id", "type", "t0", "t1", "value", "at"}
    assert '"alarm-0000": "no"' in log.page()                                     # the next shift sees the last answer


@pytest.mark.parametrize("bad", [{"id": "alarm-0009", "value": "yes"}, {"id": "alarm-0000", "value": "<b>"}, {"value": "yes"}, [], "x"])
def test_nothing_else_is_written(tmp_path, bad):
    log = shift(tmp_path)
    with pytest.raises(ValueError):
        log.answer(bad)
    assert not list(tmp_path.glob("answers*"))


def post(url, body, **headers):
    q = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        return urllib.request.urlopen(q, timeout=10).status
    except urllib.error.HTTPError as e:
        return e.code


def test_the_live_server_takes_answers_only_from_its_own_page(tmp_path):
    live = LiveView()
    live.shift = shift(tmp_path)
    srv = serve(live, port=0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        ok = {"id": "alarm-0000", "value": "unsure"}
        assert post(base + "/shift/answer", ok, Origin="http://evil.example") == 403
        assert post(base + "/shift/answer", ok, **{"Content-Type": "text/plain"}) == 403
        assert post(base + "/shift/answer", ok, Host="evil.example") == 403
        assert not list(tmp_path.glob("answers*"))
        assert post(base + "/shift/answer", ok, Origin=base) == 200
        assert post(base + "/shift/answer", {"id": "?", "value": "yes"}, Origin=base) == 400
        assert post(base + "/other", ok, Origin=base) == 404
    finally:
        srv.shutdown()
    assert len(list(tmp_path.glob("answers*"))) == 1


def test_the_page_tells_where_the_answers_go_and_nothing_of_the_opinion(tmp_path):
    page = shift(tmp_path).page(links=False)
    assert "сохраняются в файл" in page and "мнени" not in page.lower() and "opinion" not in page
    other = ShiftLog()
    r = np.random.default_rng(0)
    for a in range(0, 200, 5):
        other(10 * r.normal(size=(8, 500)), NAMES[:8], 100, a + 5.0, [al(20)])
    assert "только в этом браузере" in other.page()


def test_the_comparison_counts_colours_by_the_doctors_answers(tmp_path):
    import compare_opinions as co

    def write(key, answers, second):
        t = np.arange(1, 401)
        old = np.where((t >= 100) & (t < 115) | (t >= 300) & (t < 312), .8, .1)
        with open(tmp_path / f"opinion_{key}.csv", "w") as fh:
            fh.write("t_s,present,second\n" + "".join(f"{a},{b},{c}\n" for a, b, c in zip(t, old, second(t))))
        with open(tmp_path / f"answers_{key}.jsonl", "w") as fh:
            for t0, v in answers:                                   # the second answer about the alarm at 80 s replaces the first
                fh.write(json.dumps({"session": key, "id": str(t0), "type": "seizure", "t0": t0, "t1": t0 + 30, "value": v, "at": "x"}) + "\n")
    write("a", [(80, "no"), (80, "yes"), (280, "no")], lambda t: np.where(t < 200, .9, .1))
    write("b", [(80, "yes"), (280, "unsure")], lambda t: np.full(len(t), .1))
    (tmp_path / "answers_c.jsonl").write_text(json.dumps({"session": "c", "id": "0", "type": "seizure", "t0": 5, "t1": 35, "value": "yes", "at": "x"}) + "\n")
    r = co.compare([tmp_path])
    assert (r["yes"]["n"], r["yes"]["red"]) == (2, 1) and (r["no"]["n"], r["no"]["red"]) == (1, 0) and r["unsure"]["n"] == 1 and r["without_opinion"] == 1
    assert r["decision"] == "мало данных"


def test_an_episode_of_several_runs_is_red_when_any_of_them_is():
    import compare_opinions as co

    t = np.arange(1, 301.0)
    p, q = np.full(300, .1), np.full(300, .1)
    p[99:110] = p[149:160] = .8
    p[200:203] = .8                                     # three seconds are no alarm
    q[104] = .9
    assert co.red(t, p, q, 80, 180) is True and co.red(t, p, q, 140, 180) is False
    assert co.red(t, p, q, 195, 225) is None and co.red(t, p, q, 900, 930) is None
