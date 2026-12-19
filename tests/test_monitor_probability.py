"""Increment 142 (docs/preregistration_increment142.md): probability trace of the learned monitor."""
import copy
import json

import numpy as np
import pytest

from neurolens.contracts import MonitorSummary
from neurolens.layer4_detect.ml_ictal import SMOOTH_EPOCHS
from neurolens.realtime.ml_stream import StreamingIctalML
from test_ml_ictal import _StubModel, _fake_features, _windows


def _run(thr=0.8, min_epochs=10, record=True):
    f = _fake_features(n=600, seizure=(300, 380))
    st = StreamingIctalML(_StubModel(), threshold=thr, min_epochs=min_epochs, record=record)
    alarms = []
    for t0, w in _windows(f):
        for e in st.update(t0, w):
            alarms.append((t0 + e.t_start, t0 + e.t_end))
    return st, alarms


def test_trace_is_the_rolling_mean_and_matches_alarms():           # criterion 1
    st, alarms = _run()
    assert alarms
    t, p = np.asarray(st.trace_t), np.asarray(st.trace_p)
    assert len(t) == st.n_scored and ((p >= 0) & (p <= 1)).all()
    # every alarm span contains >= min_epochs consecutive epochs with smoothed probability >= threshold (grid tolerance +-1)
    a, b = alarms[0]
    inside = (t >= a - 1) & (t <= b + 1)
    run = best = 0
    for v in (p[inside] >= st.threshold):
        run = run + 1 if v else 0
        best = max(best, run)
    assert best >= st.min_epochs
    # the series is a causal rolling mean of the raw probability: re-derive it from the model on the same stream
    f = _fake_features(n=600, seizure=(300, 380))
    st2 = StreamingIctalML(_StubModel(), threshold=0.8, min_epochs=10, record=True)
    raw = []
    orig = st2.model.predict_proba
    st2.model.predict_proba = lambda X: (lambda q: (raw.extend(q.tolist()), q)[1])(orig(X))
    for t0, w in _windows(f):
        st2.update(t0, w)
    sm = [float(np.mean(raw[max(0, i + 1 - SMOOTH_EPOCHS):i + 1])) for i in range(len(raw))]
    assert np.allclose(sm, list(st2.trace_p))


def test_recording_does_not_change_decisions():                     # criterion 2 (stream level)
    _, a1 = _run(record=True)
    _, a2 = _run(record=False)
    assert a1 == a2
    assert _run(record=False)[0].probability_trace("x") is None


def test_binned_trace_size_and_bounds():                            # criteria 3 and 4
    st, _ = _run()
    pt = st.probability_trace("stub", max_bins=720)
    assert pt["n_epochs"] == st.n_scored and len(pt["p_max"]) <= 720 and all(0 <= v <= 1 for v in pt["p_max"])
    # 24 h at 1 s epochs, 720 bins: JSON <= 30 KB
    st.trace_t.clear(); st.trace_p.clear()
    rng = np.random.default_rng(0)
    for i in range(86_400):
        st.trace_t.append(float(i)); st.trace_p.append(float(rng.random()))
    big = st.probability_trace("stub", max_bins=720)
    assert len(big["p_max"]) == 720 and len(json.dumps(big, separators=(",", ":"))) <= 30_000


def test_monitor_contract_and_no_ml(demo_edf, configs):             # criteria 2 (monitor level) and 5
    from neurolens.realtime.monitor import RealtimeMonitor
    from neurolens.realtime.stream import EdfReplaySource

    cfg = copy.deepcopy(configs)
    s_ml = RealtimeMonitor(cfg, learned=True).run(EdfReplaySource(demo_edf, chunk_s=cfg.realtime.step_s))
    assert s_ml.probability is not None and s_ml.probability.n_epochs > 0 and s_ml.probability.threshold == cfg.ml.realtime.threshold
    off = RealtimeMonitor(cfg, learned=True)
    off._ml.record = False
    s_off = off.run(EdfReplaySource(demo_edf, chunk_s=cfg.realtime.step_s))
    assert s_off.probability is None
    key = lambda s: [(a.id, a.type, a.t_start, a.t_end, a.confidence) for a in s.alarms]  # noqa: E731
    assert key(s_ml) == key(s_off) and s_ml.n_alarms_raised == s_off.n_alarms_raised
    assert RealtimeMonitor(cfg, learned=False).run(EdfReplaySource(demo_edf, chunk_s=cfg.realtime.step_s)).probability is None
    d = s_ml.model_dump(mode="json")
    d.pop("probability")
    assert MonitorSummary.model_validate(d).probability is None        # old JSON stays valid
    MonitorSummary.model_validate(json.loads(s_ml.model_dump_json()))


def test_regional_view_carries_probability_and_alarm_pmax(tmp_path):  # criterion 6 (data side)
    from neurolens.layer3_features.regional import STANDARD_1020
    from neurolens.outputs.regional_view import write_regional_html
    ch, fs = list(STANDARD_1020), 100.0
    x = 5 * np.random.default_rng(0).standard_normal((len(ch), int(120 * fs)))
    pr = {"detector": "d", "threshold": 0.7, "min_epochs": 5, "smooth_epochs": 5, "n_epochs": 100, "bin_s": 5.0, "t0": 0.0,
          "p_max": [0.1] * 4 + [0.9] * 4 + [0.1] * 16, "p_mean": [0.1] * 24, "note": "n"}
    al = [{"id": "a", "type": "seizure", "severity": "warning", "t_start": 20.0, "t_end": 40.0, "confidence": 0.8,
           "channels": ["T3"], "message": {"ru": "r", "uz": "u"}, "is_critical_finding": False}]
    out = tmp_path / "p.html"
    write_regional_html(str(out), x, ch, fs, {}, monitor={"alarms": al, "probability": pr})
    html = out.read_text(encoding="utf-8")
    assert '"prob":{' in html.replace(" ", "") and '"pmax":0.9' in html.replace(" ", "")
    out2 = tmp_path / "q.html"
    write_regional_html(str(out2), x, ch, fs, {}, monitor={"alarms": al})
    h2 = out2.read_text(encoding="utf-8").replace(" ", "")
    assert '"prob":null' in h2 and '"pmax":null' in h2
