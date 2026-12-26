"""Stream self-diagnosis (increment 131): synthetic streams with known faults."""
import numpy as np

from neurolens.realtime.selfcheck import StreamSelfCheck

FS = 100.0
NAMES = ["Fp1", "Fp2", "C3", "C4"]


def feed(sc, secs=40, chunk_s=2.0, fault=None, seed=0):
    rng = np.random.default_rng(seed)
    t, k = 0.0, 0
    while t < secs:
        n = int(chunk_s * FS)
        x = rng.normal(0, 20, (len(NAMES), n))
        ts = t
        wall = t
        if fault:
            x, ts, wall = fault(x, t, k)
        sc.update(x, ts, wall)
        t += chunk_s
        k += 1


def test_clean_stream_is_ok():
    sc = StreamSelfCheck(NAMES, FS)
    feed(sc)
    s = sc.status()
    assert s["status"] == "ok" and s["n_issues"] == 0 and s["note_ru"] == ""


def test_flat_channel_degraded():
    sc = StreamSelfCheck(NAMES, FS)
    feed(sc, fault=lambda x, t, k: (np.vstack([x[:1], np.zeros((1, x.shape[1])), x[2:]]), t, t))
    s = sc.status()
    assert s["status"] == "degraded" and s["bad_channels"] == ["Fp2"] and s["kinds"] == ["channel_flat"]


def test_gap_is_unreliable_then_recovers():
    sc = StreamSelfCheck(NAMES, FS)
    feed(sc, secs=20, fault=lambda x, t, k: (x, t + (3.0 if k >= 4 else 0.0), t))   # 3 s of samples lost at chunk 4
    assert "data_gap" in sc.status()["kinds"] and sc.status()["status"] == "unreliable"
    assert "отсутствие тревог не означает" in sc.status()["note_ru"]
    feed_more = StreamSelfCheck(NAMES, FS)
    feed(feed_more, secs=100, fault=lambda x, t, k: (x, t + (3.0 if k == 4 else 0.0), t))   # one gap, later the stream is fine
    assert feed_more.status()["status"] == "degraded"       # not recent any more, still recorded


def test_saturated_noisy_nonfinite():
    sc = StreamSelfCheck(NAMES, FS)

    def f(x, t, k):
        x = x.copy()
        x[0] += 5000.0
        x[1] *= 40.0
        if k == 3:
            x[2, 5] = np.nan
        return x, t, t
    feed(sc, secs=30, fault=f)
    kinds = set(sc.status()["kinds"])
    assert {"channel_saturated", "channel_noisy", "non_finite"} <= kinds


def test_stall_and_drift_need_wall_clock():
    sc = StreamSelfCheck(NAMES, FS)
    feed(sc, secs=20, fault=lambda x, t, k: (x, t, t + (30.0 if k >= 5 else 0.0)))      # wall clock jumps 30 s
    assert "stream_stalled" in sc.status()["kinds"]
    sd = StreamSelfCheck(NAMES, FS)
    feed(sd, secs=90, fault=lambda x, t, k: (x, t, t * 1.05))                              # wall clock 5 % slower than the stream
    assert "clock_drift" in sd.status()["kinds"]
    sn = StreamSelfCheck(NAMES, FS)
    rng = np.random.default_rng(1)
    for k in range(30):
        sn.update(rng.normal(0, 20, (4, 200)), k * 2.0)                                   # no wall clock: no stall/drift judgement
    assert sn.status()["status"] == "ok"


def test_most_channels_bad_is_unreliable():
    sc = StreamSelfCheck(NAMES, FS)
    feed(sc, fault=lambda x, t, k: (np.vstack([x[:1], np.zeros((3, x.shape[1]))]), t, t))
    assert sc.status()["status"] == "unreliable"


def test_monitor_integration_warns_on_faulty_stream(tmp_path):
    from neurolens.realtime.monitor import RealtimeMonitor
    from neurolens.realtime.stream import Chunk, StreamSource

    class Src(StreamSource):
        channel_names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
        sampling_rate_hz = 200.0

        def __init__(self, flat):
            self.flat = flat
            self.source_name = "synthetic"

        def chunks(self):
            rng = np.random.default_rng(0)
            for a in range(0, 60 * 200, 1000):
                x = rng.normal(0, 20, (10, 1000))
                if self.flat:
                    x[:] = 0.0
                yield Chunk(data=x, t_start=a / 200.0)

    ok = RealtimeMonitor(); ok.run(Src(False))
    assert ok.selfcheck_status["status"] == "ok"
    mon = RealtimeMonitor()
    summ = mon.run(Src(True))
    assert mon.selfcheck_status["status"] == "unreliable"
    assert any(w.startswith("stream_unreliable") for w in summ.warnings)


def test_offset_of_the_ecg_is_no_fault_but_a_lost_lead_is():
    names = ["Fp1", "ECG"]
    x = np.random.default_rng(0).normal(0, 20, (2, 3000))
    x[1] = 60 * x[1] + 60000.0
    ok, lost = StreamSelfCheck(names, FS), StreamSelfCheck(names, FS)
    ok.update(x, 0.0)
    lost.update(np.vstack([x[0], np.zeros(3000)]), 0.0)
    assert ok.status()["status"] == "ok" and lost.status()["bad_channels"] == ["ECG"]
