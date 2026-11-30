import json
import threading
import urllib.request

import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.realtime.live import LiveView, serve
from neurolens.realtime.monitor import RealtimeMonitor
from neurolens.realtime.stream import Chunk, StreamSource


class Fake(StreamSource):
    def __init__(self, secs=60, fs=200.0):
        rng = np.random.default_rng(2)
        self.channel_names = list(STANDARD_1020)
        self.sampling_rate_hz = fs
        self.reference = "unknown"
        t = np.arange(int(secs * fs)) / fs
        x = 5 * rng.standard_normal((len(self.channel_names), t.size))
        for c in ("O1", "O2"):
            x[self.channel_names.index(c)] += 20 * np.sin(2 * np.pi * 10 * t)
        self.x, self.fs, self.source_name = x.astype(np.float32), fs, "fake"

    def chunks(self):
        step = int(5 * self.fs)
        for a in range(0, self.x.shape[1], step):
            yield Chunk(data=self.x[:, a:a + step], t_start=a / self.fs)


def test_observer_gets_every_chunk_and_live_page_renders():
    live = LiveView(min_interval_s=0.0)
    mon = RealtimeMonitor(patient=None)
    mon.observer = live
    summary = mon.run(Fake(60))
    st = live.state()
    assert st["t_end_s"] == 60.0 and st["channels"] == 19 and summary.n_windows > 0
    html = live.render(force=True)
    assert '"live":{' in html and '"buffer_s":60.0' in html and "LV" in html


def test_buffer_trim_shifts_alarm_times_and_drops_old():
    live = LiveView(max_s=30.0, min_interval_s=0.0)
    fs = 200.0
    names = list(STANDARD_1020)
    rng = np.random.default_rng(1)
    alarm = {"id": "a", "type": "seizure", "severity": "critical", "t_start": 50.0, "t_end": 60.0, "confidence": 0.9, "channels": [], "message": {"ru": "", "uz": ""}}
    old = dict(alarm, id="o", t_start=2.0, t_end=8.0)
    for k in range(12):           # 60 s in 5 s chunks, buffer keeps 30 s
        live(5 * rng.standard_normal((len(names), 1000)), names, fs, 5.0 * (k + 1), [old, alarm])
    x, n, f, t0, t_end, al = live._snapshot()
    assert x.shape[1] == 6000 and abs(t0 - 30.0) < 1e-6 and t_end == 60.0
    assert [a["id"] for a in al] == ["a"] and al[0]["t_start"] == 20.0 and al[0]["t_end"] == 30.0


def test_server_serves_frame_state_and_binds_locally():
    live = LiveView(min_interval_s=0.0)
    srv = serve(live, port=0)
    port = srv.server_address[1]
    assert srv.server_address[0] == "127.0.0.1"
    try:
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/frame", timeout=5).read().decode()
        assert "Ожидание данных" in body                        # nothing streamed yet
        mon = RealtimeMonitor(patient=None); mon.observer = live; mon.run(Fake(30))
        live.finished = True
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/frame", timeout=5).read().decode()
        assert '"finished":true' in body
        s = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/state.json", timeout=5).read())
        assert s["finished"] and s["t_end_s"] == 30.0
        assert "iframe" in urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode()
    finally:
        srv.shutdown()


def test_cli_exposes_live():
    from neurolens.cli import build_parser
    a = build_parser().parse_args(["live", "x.edf", "--speed", "20", "--port", "9000", "--no-hold"])
    assert a.speed == 20 and a.port == 9000 and a.hold is False and a.file == "x.edf"
