"""Increment 161: the detector of repeating shapes in the streaming monitor."""
import dataclasses

import numpy as np
import pytest

from conftest import build_signal
from neurolens.contracts.alarms import AlarmType
from neurolens.contracts.signal import PatientInfo
from neurolens.layer4_detect import periodic_discharges as shapes
from neurolens.layer4_detect.periodic import PeriodicPatternDetector
from neurolens.layer4_detect.ml_ictal import load_model
from neurolens.realtime.monitor import RealtimeMonitor
from neurolens.realtime.periodic_stream import StreamingPeriodic
from neurolens.realtime.stream import Chunk, StreamSource
from test_periodic_shape import FS, add, background, train


class Source(StreamSource):
    def __init__(self, data, fs=FS, names=None, chunk_s=5.0):
        sig = build_signal(data, fs)
        self.x, self.channel_names, self.sampling_rate_hz, self.n = sig.signal, names or list(sig.channel_names), fs, int(chunk_s * fs)

    def chunks(self):
        for a in range(0, self.x.shape[1], self.n):
            yield Chunk(self.x[:, a:a + self.n], a / self.sampling_rate_hz)


@pytest.fixture(scope="module")
def cfg(configs):
    return dataclasses.replace(configs, realtime=configs.realtime.model_copy(update={"periodic_shapes": True, "step_s": 15.0}))


@pytest.fixture(scope="module")
def sick():
    """8 minutes; discharges on the right from the 6th minute on, 40 s."""
    return add(background(480, 3), train(1.2, 370, 410), 80, 90, "F8", .5)


def feed(cfg, data, chunk_s=5.0, fs=FS, names=None):
    src = Source(data, fs, names, chunk_s)
    s = StreamingPeriodic(load_model(cfg.ml_model_path(cfg.thresholds.periodic_routine_model)), cfg.thresholds, cfg.filters, src.channel_names, fs, PatientInfo(age_years=40))
    at = [(round(c.t_start + c.data.shape[1] / fs), e) for c in src.chunks() for e in s.push(c.data)]
    return s, at


def changed(data, t0, t1, value):
    out = {c: x.copy() for c, x in data.items()}
    for x in out.values():
        x[int(t0 * FS):int(t1 * FS)] = value
    return out


def test_alarm_soon_after_the_onset(cfg, sick, tmp_path):
    m = RealtimeMonitor(cfg, patient=PatientInfo(age_years=40), out_dir=tmp_path)
    r = m.run(Source(sick))
    al = [a for a in r.alarms if a.type.value.startswith("periodic")]
    assert [a.type for a in al] == [AlarmType.PERIODIC] and al[0].is_critical_finding and al[0].severity.value == "warning"
    assert 360 < al[0].t_start < al[0].t_end < 420 and al[0].window_index * 15 + 30 <= 440               # told within a minute of the end of the train
    assert "справа" in al[0].message.ru and "1.2 в секунду" in al[0].message.ru and al[0].message.en
    assert al[0].fragment_path and not [a for a in r.alarms if a.type == AlarmType.IIC]
    assert [(p.level, p.code, p.lateralization) for p in r.periodic.patterns] == [("sure", "lpds", "right")] and r.periodic.searched_s > 400
    assert any("5 минут" in n.ru for n in r.notes)


def test_size_of_the_chunks_does_not_matter(cfg, sick):
    a, b = (feed(cfg, sick, c)[0].patterns() for c in (1.0, 61.0))
    assert [e.model_dump() for e in a] == [e.model_dump() for e in b] and len(a) == 1


def test_same_marks_as_on_the_recording(cfg, sick):
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer2_preprocess.reref import rereference

    model = load_model(cfg.ml_model_path(cfg.thresholds.periodic_routine_model))
    whole = shapes.detect(rereference(apply_filters(build_signal(sick, FS), cfg.filters), "average"), model, cfg.thresholds, None, long=True)
    stream = feed(cfg, sick)[0].patterns()
    assert len(whole) == len(stream) == 1 and abs(whole[0].t_start - stream[0].t_start) < 2 and abs(whole[0].t_end - stream[0].t_end) < 2


def test_every_window_is_searched_once_and_little_is_kept(cfg, monkeypatch):
    starts, real = [], shapes.chains
    monkeypatch.setattr(shapes, "chains", lambda x, first=0: starts.append((x.shape[1] / 128, first / 128)) or [])
    monkeypatch.setattr("neurolens.realtime.periodic_stream.KEEP_S", 360)
    s, _ = feed(cfg, background(900, 5), 30.0)
    assert real is not shapes.chains and s.x.shape == (19, 360 * 128) and s._raw[0].shape[1] < 80 * FS
    assert s.searched_s == (840 - 16) // 4 * 4 + 4 and max(n for n, _ in starts) == 360


def test_a_long_gap_starts_the_background_anew(cfg, sick):
    off = changed(sick, 200, 260, 0)
    s, at = feed(cfg, off)
    assert 260 <= s.start_s <= 262 and at == []                                                                # 5 minutes after the gap are not there yet
    s, at = feed(cfg, changed(sick, 100, 103, np.nan))
    assert s.start_s == 0 and [e.localization.lateralization for _, e in at if "periodic_doubt" not in e.metadata] == ["right"]


def test_ecg_channel_is_read_from_the_stream(cfg):
    beats = train(1.1, 0, 420, cv=.03)
    data = add(background(420, 4), beats, 22, 90, (-.9, -.6), 1.2, slow=0)
    src = Source(data)
    ecg = np.zeros((1, src.x.shape[1]), np.float32)
    for b in beats:
        ecg[0, int(b * FS):int(b * FS) + 8] = 800
    src.x, src.channel_names = np.vstack([src.x, ecg]), [*src.channel_names, "ECG"]
    s = StreamingPeriodic(load_model(cfg.ml_model_path(cfg.thresholds.periodic_routine_model)), cfg.thresholds, cfg.filters, src.channel_names, FS)
    found = [e for c in src.chunks() for e in s.push(c.data)]
    heard = np.asarray(s.qrs)
    assert found == [] and np.mean([np.abs(heard - b).min() < .05 for b in beats if 1 < b < 355]) > .98 and np.diff(heard).min() > .33


def test_discharges_from_the_first_second_are_told_as_unverified_pulse(cfg):
    data = background(400, 6)
    for part in range(12):
        data = add(data, train(1.5, 1, 399, cv=.08, seed=7)[part::12], 50 + 5 * (part % 4), 90 + 12 * (part % 5), "T4", .5)
    r = RealtimeMonitor(cfg, patient=PatientInfo(age_years=40)).run(Source(data))
    al = [a for a in r.alarms if a.type.value.startswith(("periodic", "pulse"))]
    assert [a.type for a in al] == [AlarmType.PULSE_UNVERIFIED] and al[0].severity.value == "info" and not al[0].is_critical_finding
    assert "90 в минуту" in al[0].message.ru and r.periodic.patterns[0].level == "no_ecg"


def test_who_keeps_the_first_detector(cfg, configs, sick):
    child = RealtimeMonitor(cfg, patient=PatientInfo(age_years=10))
    assert child._periodic_model is None and RealtimeMonitor(configs)._periodic_model is None or configs.realtime.periodic_shapes
    assert RealtimeMonitor(cfg, patient=PatientInfo(postmenstrual_age_weeks=40))._periodic_model is None
    few = Source({c: x[:int(60 * FS)] for c, x in sick.items()})
    k = [i for i, c in enumerate(few.channel_names) if c.upper() != "PZ"]
    few.x, few.channel_names = few.x[k], [few.channel_names[i] for i in k]
    m = RealtimeMonitor(cfg)
    r = m.run(few)
    assert r.periodic is None and any(isinstance(d, PeriodicPatternDetector) for d in m._window_detectors)
    assert not any("5 минут" in n.ru for n in r.notes)


def test_a_failure_of_the_search_does_not_stop_the_monitor(cfg, sick, monkeypatch):
    def broken(self, data):
        raise RuntimeError("boom")

    monkeypatch.setattr(StreamingPeriodic, "push", broken)
    m = RealtimeMonitor(cfg)
    r = m.run(Source({c: x[:int(60 * FS)] for c, x in sick.items()}))
    assert r.n_windows == 3 and any("periodic_search_stopped" in w for w in r.warnings) and any(isinstance(d, PeriodicPatternDetector) for d in m._window_detectors)


def test_alarm_rules_that_were_there_did_not_change(configs):
    a = configs.realtime.alarms
    assert (a["iic"].min_confidence, a["iic"].persistence_windows, a["iic"].refractory_s) == (.55, 2, 120.0)
    assert (a["seizure"].min_confidence, a["seizure"].persistence_windows, a["seizure"].refractory_s) == (.6, 2, 60.0)
