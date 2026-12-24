"""Increment 156 (D206): periodic discharges on routine EEG found by a shape that repeats, not by sharp bends."""
import copy
import re

import numpy as np
import pytest

from conftest import CH21, build_signal
from neurolens.contracts.events import AcnsModifiers, DetectionResult, Event
from neurolens.contracts.signal import ClinicalContext, PatientInfo
from neurolens.critical.safety import scan_critical_findings, scan_review_findings
from neurolens.layer2_preprocess.filters import apply_filters
from neurolens.layer4_detect import periodic_discharges as shapes
from neurolens.layer4_detect.ml_ictal import load_model
from neurolens.pipeline.pipeline import Pipeline, rereference

FS = 256.0
XY = {"FP1": (-.3, .95), "FP2": (.3, .95), "F7": (-.8, .6), "F3": (-.4, .5), "FZ": (0, .5), "F4": (.4, .5), "F8": (.8, .6),
      "T3": (-1, 0), "C3": (-.5, 0), "CZ": (0, 0), "C4": (.5, 0), "T4": (1, 0), "T5": (-.8, -.6), "P3": (-.4, -.5), "PZ": (0, -.5),
      "P4": (.4, -.5), "T6": (.8, -.6), "O1": (-.3, -.95), "O2": (.3, -.95)}


def background(seconds, seed=0, uv=9.0):
    """Pink noise with an alpha rhythm at the back, partly shared by neighbours."""
    rng, n = np.random.default_rng(seed), int(seconds * FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    pink = lambda: np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.maximum(f, .7) ** .8, n)  # noqa: E731
    src = {c: pink() for c in XY}
    out = {}
    for c in CH21:
        if c.upper() not in XY:
            out[c] = np.zeros(n)
            continue
        w = {k: np.exp(-((XY[k][0] - XY[c.upper()][0]) ** 2 + (XY[k][1] - XY[c.upper()][1]) ** 2) / .18) for k in XY}
        v = sum(w[k] * src[k] for k in XY)
        out[c] = uv * v / v.std() + (12 if c.upper()[0] in "OP" else 3) * np.sin(2 * np.pi * 10 * np.arange(n) / FS + rng.uniform(0, 1))
    return out


def add(data, times, width_ms, uv, centre, spread, slow=.4):
    t = np.arange(len(next(iter(data.values())))) / FS
    s = width_ms / 2355
    v = sum(-np.exp(-(t - q) ** 2 / 2 / s ** 2) + slow * np.exp(-(t - q - .06 - 2.2 * s) ** 2 / 2 / (.06 + s) ** 2) for q in times)
    x0, y0 = XY[centre] if isinstance(centre, str) else centre
    return {c: x + (uv * np.exp(-((XY[c.upper()][0] - x0) ** 2 + (XY[c.upper()][1] - y0) ** 2) / 2 / spread ** 2) * v if c.upper() in XY else 0)
            for c, x in data.items()}


def train(hz, t0, t1, cv=.05, seed=1):
    t = t0 + np.cumsum(np.random.default_rng(seed).normal(1 / hz, cv / hz, int((t1 - t0) * hz * 1.3)))
    return t[t < t1]


@pytest.fixture(scope="module")
def model(configs):
    return load_model(configs.ml_model_path(configs.thresholds.periodic_routine_model))


def run(configs, model, data, qrs=None, **kw):
    return shapes.detect(rereference(apply_filters(build_signal(data, FS), configs.filters), scheme="average"), model, configs.thresholds, qrs, **kw)


def test_model_file_names_its_features_and_thresholds(model):
    assert tuple(model.feature_names) == shapes.FEATURES
    assert model.meta["review_threshold"] < model.meta["critical_threshold"]


def test_discharges_of_ordinary_width_on_one_side(configs, model):
    ev = run(configs, model, add(background(180), train(1.2, 60, 100), 80, 90, "T3", .5))
    assert [e.code for e in ev] == ["lpds"] and ev[0].localization.lateralization == "left" and "T3" in ev[0].localization.channels
    e = ev[0]
    assert abs(e.acns.frequency_hz - 1.2) < .2 and abs(e.t_start - 60) < 6 and abs(e.t_end - 100) < 6 and not e.acns.iic
    assert "periodic_doubt" not in e.metadata and e.confidence >= .5 and e.metadata["longest_run_s"] >= 10


def test_discharges_over_the_whole_head(configs, model):
    ev = run(configs, model, add(background(180, 2), train(1.8, 60, 100), 90, 110, (0, .4), 1.0))
    assert [e.code for e in ev] == ["gpds"] and ev[0].acns.iic and ev[0].localization.lateralization == "generalized"


def test_background_alone_and_a_few_seconds_give_nothing(configs, model):
    assert run(configs, model, background(180, 3)) == []
    assert run(configs, model, add(background(180, 3), train(1.2, 60, 66), 80, 90, "T3", .5)) == []


def test_heartbeat_is_found_and_removed(configs, model):
    beats = train(1.1, 0, 180, cv=.03)
    pulse = add(background(180, 4), beats, 22, 90, (-.9, -.6), 1.2, slow=0)
    x = shapes.prepare(rereference(apply_filters(build_signal(pulse, FS), configs.filters), scheme="average"))
    found = shapes.find_heartbeat(x, shapes.heart_band(40)) / shapes.FS
    assert np.mean([np.abs(found - b).min() < .05 for b in beats[2:-2]]) > .9
    assert {e.metadata.get("periodic_doubt") for e in run(configs, model, pulse)} <= {"no_ecg"}      # nobody checked it (increment 160)
    assert run(configs, model, pulse, qrs=beats.tolist()) == []                          # the same with the ECG channel
    both = [e for e in run(configs, model, add(pulse, train(1.7, 60, 100), 80, 90, "F8", .5)) if e.metadata.get("periodic_doubt") != "no_ecg"]
    assert [(e.code, e.localization.lateralization) for e in both] == [("lpds", "right")]


def test_discharges_that_fill_the_recording_and_the_heartbeat(configs, model, monkeypatch):
    """Increment 159: a train at a cardiac rate from the first second to the last is taken for the pulse. The check of the beat did not
    pass and is off; an ECG channel helps."""
    prepared = lambda d: shapes.prepare(rereference(apply_filters(build_signal(d, FS), configs.filters), scheme="average"))  # noqa: E731
    sick = background(180, 6)
    for part in range(12):                                              # sizes and widths differ from discharge to discharge
        times = train(1.5, 1, 179, cv=.08, seed=7)[part::12]
        sick = add(sick, times, 50 + 5 * (part % 4), 90 + 12 * (part % 5), "T4", .5)
    beats = train(1.1, 0, 180, cv=.03)
    assert shapes.CHECK_BEAT is False and shapes.find_heartbeat(prepared(sick), shapes.heart_band(40)) is not None      # the known fault
    doubt = run(configs, model, sick)                                   # increment 160: no ECG channel, so the reader is told
    assert [e.metadata.get("periodic_doubt") for e in doubt] == ["no_ecg"] and doubt[0].confidence < .5
    review = scan_review_findings(DetectionResult(events=doubt))
    assert [f.code for f in review] == ["periodic_review"] and "пульс" in review[0].text.ru and "в минуту" in review[0].text.ru
    assert not scan_critical_findings(DetectionResult(events=doubt))
    n = [re.findall(r"\d+(?:[.:]\d+)?", s) for s in (review[0].text.ru, review[0].text.uz, review[0].text.en)]
    assert n[0] == n[1] == n[2]
    quiet = configs.thresholds.model_copy(update={"periodic_pulse_warning": False})
    assert shapes.detect(rereference(apply_filters(build_signal(sick, FS), configs.filters), scheme="average"), model, quiet) == []
    marked = lambda ev: bool(ev) and ev[0].localization.lateralization == "right" and "periodic_doubt" not in ev[0].metadata  # noqa: E731
    assert marked(run(configs, model, sick, qrs=beats.tolist()))
    monkeypatch.setattr(shapes, "CHECK_BEAT", True)
    assert shapes.find_heartbeat(prepared(sick), shapes.heart_band(40)) is None and marked(run(configs, model, sick))
    both = shapes.find_heartbeat(prepared(add(sick, beats, 22, 90, (-.9, -.6), 1.2, slow=0)), shapes.heart_band(40))
    assert both is None or np.mean([np.abs(both / shapes.FS - b).min() < .05 for b in beats[2:-2]]) > .8


def test_missing_electrodes_leave_the_old_detector_in_charge(configs, model):
    d = background(60)
    d.pop("T3")
    assert run(configs, model, d) is None


def test_the_focus_of_a_wide_field_is_its_negative_pole():
    x = np.array([XY[c][0] for c in shapes.CHANNELS])
    assert shapes.side_of(shapes.focus(-np.where(x < 0, 1, -.95) * np.abs(x))) == "left"        # negative on the left, equally positive on the right
    assert shapes.side_of(shapes.focus(np.where(x < 0, 1, -.3) * np.abs(x))) == "left"          # one strong pole decides whatever its sign
    assert shapes.side_of(shapes.focus(-np.ones(19))) == "generalized"


def chain(t0, t1, hz, side, score=5.0):
    f = [-1. if (XY[c][0] < 0) == (side == "left") and XY[c][0] else .1 for c in shapes.CHANNELS]
    return {"t0": t0, "t1": t1, "hz": hz, "n": 12, "score": score, "cv": .1, "width_ms": 70., "amplitude": 80., "channel": 0, "field": f}


def test_chains_are_joined_into_one_pattern():
    a = shapes.merge_chains([chain(10, 24, 1.0, "left"), chain(20, 40, 1.1, "left"), chain(100, 115, 1.0, "left")])
    assert [(p["t0"], p["t1"], p["side"]) for p in a] == [(10, 40, "left"), (100, 115, "left")]
    two = shapes.merge_chains([chain(10, 30, 1.0, "left"), chain(12, 32, 1.6, "right")])
    assert [p["side"] for p in two] == ["bilateral_independent"]


def shape_event(sure=True, code="lpds", hz=1.1, t0=192.0):
    return Event(code=code, label_ru=code, label_uz=code, group="periodic", t_start=t0, t_end=t0 + 60, confidence=.7 if sure else .45,
                 localization={"channels": ["F7", "T3"], "lateralization": "left"}, acns=AcnsModifiers(frequency_hz=hz, iic=1.5 <= hz <= 2.5),
                 metadata={"detector": "repeating_shape", "longest_run_s": 30.0, **({} if sure else {"periodic_doubt": "unsure"})})


def test_marks_red_for_sure_and_yellow_for_weak(configs):
    red = scan_critical_findings(DetectionResult(events=[shape_event(), shape_event(t0=600.0), shape_event(False, t0=900.0)]))
    assert [f.code for f in red] == ["periodic_discharges"]                               # one mark, slow rates count too
    assert "3:12" in red[0].text.ru and "10:00" in red[0].text.ru and "15:00" not in red[0].text.ru
    yellow = scan_review_findings(DetectionResult(events=[shape_event(False)]))
    assert [f.code for f in yellow] == ["periodic_review"] and "3:12" in yellow[0].text.ru
    fast = scan_critical_findings(DetectionResult(events=[shape_event(hz=2.0)]))[0]
    for f in (*red, *yellow, fast):
        n = [re.findall(r"\d+(?:[.:]\d+)?", t) for t in (f.text.ru, f.text.uz, f.text.en)]
        assert n[0] == n[1] == n[2]
    assert "приступ" in fast.text.ru


def test_a_weak_mark_decides_nothing(configs):
    from neurolens.layer5_reasoning.clinico_eeg import clinico_eeg
    from neurolens.layer3_features.norms import NormsEngine
    from neurolens.layer5_reasoning.physiology import PhysiologyEngine
    from neurolens.outputs.case_dictionary import load_dictionary
    from neurolens.outputs.case_model import build_case

    label = lambda e: PhysiologyEngine(NormsEngine(configs.norms)).label_event(e, PatientInfo(age_years=40)).value  # noqa: E731
    assert label(shape_event()) == "pathologic" and label(shape_event(False)) == "uncertain"
    no_ecg = shape_event(False)
    no_ecg.metadata["periodic_doubt"] = "no_ecg"
    assert label(no_ecg) == "uncertain"
    r = {"recording": {"patient": {"age_years": 40}, "duration_s": 1200.0, "context": {}, "quality": {"flags": []}},
         "events": [shape_event(False).model_dump(mode="json")], "report": {"impression": {"ru": "x", "uz": "x"}}}
    c = build_case(r, load_dictionary(), configs.thresholds)
    assert c["findings"] == [] and not c["minor"][0]["urgent"] and "рочно" not in c["minor"][0]["entry"]["ask_neurologist"]["ru"]
    w = {"code": "lpds", "conf": .45, "where": [{"ch": "T3", "region": "temporal", "side": "L"}]}
    assert clinico_eeg(["афазия"], [{**w, "periodic_doubt": "unsure"}])["rows"][0]["verdict"] == "weak"


def analysed(configs, data, setting="routine", patient=None, **thr):
    cfg = copy.copy(configs)
    cfg.thresholds = configs.thresholds.model_copy(update=thr)
    sig = build_signal(data, FS)
    sig = sig.model_copy(update={"context": ClinicalContext(recording_setting=setting), "patient": PatientInfo(**(patient or {"age_years": 40}))})
    return Pipeline(config=cfg, run_ica=False).analyze_signal(sig)


def test_pipeline_routine_only_and_the_conclusion_keeps_its_input(configs):
    data = add(background(300, 5), train(1.2, 60, 120), 80, 90, "T3", .5)
    new, old = analysed(configs, data), analysed(configs, data, periodic_routine_model=None)
    pds = lambda o: [e for e in o.detection.events if e.code in ("lpds", "gpds", "bipds")]  # noqa: E731
    assert [e.metadata.get("detector") for e in pds(new)] == ["repeating_shape"]
    assert "periodic_discharges" in [f.code for f in new.report.critical_findings]
    assert all(e.metadata.get("detector") is None for e in pds(old))
    assert new.result_json["record_summary"] == old.result_json["record_summary"]
    assert (new.result_json["record_score"] or {}).get("probability") == (old.result_json["record_score"] or {}).get("probability")
    long_term = analysed(configs, data, setting="long_term", periodic_longterm=False)
    assert all(e.metadata.get("detector") is None for e in pds(long_term))
    long_term = analysed(configs, data, setting="long_term", periodic_longterm=True)
    assert [e.metadata.get("detector") for e in pds(long_term)] == ["repeating_shape"]
    assert "periodic_discharges" in [f.code for f in long_term.report.critical_findings]
    child = analysed(configs, data, setting="long_term", periodic_longterm=True, patient={"age_years": 9})
    assert all(e.metadata.get("detector") is None for e in pds(child))


def test_training_refuses_features_with_a_different_rounding():
    """The leak of v1: one source stored with five digits. Trees tell the source by the last digits, and cross-validation looks too good."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_periodic_shape import last_digits

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, len(shapes.FEATURES)))
    full = [{"chains": [{"x": list(v)} for v in x]}]
    rounded = [{"chains": [{"x": [round(float(q), 5) for q in v]} for v in x]}]
    assert last_digits(full) < .01 < .99 < last_digits(rounded)


def test_pieces_cover_a_long_recording():
    assert shapes.pieces(900.0) == [(0.0, 900.0)] and shapes.pieces(1500.0) == [(0.0, 1500.0)]
    for d in (2700.0, 5000.0, 50000.5):
        p = shapes.pieces(d)
        assert p[0][0] == 0 and p[-1][1] == d and all(400 <= b - a <= 1600 for a, b in p)
        assert all(q[0] == a[1] - shapes.COMMON_S for a, q in zip(p, p[1:]))


def test_long_recording_piece_by_piece(configs, model):
    """A train across the border of two pieces is one event at the right time; one in the last piece keeps the time of the recording."""
    data = add(add(background(1700, 11), train(1.2, 1130, 1200), 80, 90, "T3", .5), train(.9, 1600, 1640), 80, 90, "T4", .5)
    ev = run(configs, model, data, long=True)
    assert [e.localization.lateralization for e in ev] == ["left", "right"]
    assert abs(ev[0].t_start - 1130) < 10 and abs(ev[0].t_end - 1200) < 10 and abs(ev[1].t_start - 1600) < 10


def test_unused_inputs_do_not_spread_over_the_head(configs, model):
    """Siena PN10: twelve unused inputs with one and the same pulse; through the common average it looked like GPDs."""
    data = background(180, 21)
    pulse = add({c: np.zeros(int(180 * FS)) for c in ("T3",)}, train(1.2, 30, 90), 70, 90, "T3", .5)["T3"]
    names = ["FC1", "FC2", "FC5", "FC6", "CP1", "CP2", "CP5", "CP6", "F9", "F10", "P9", "P10"]
    sig = build_signal(data, FS)
    sig = sig.model_copy(update={"signal": np.vstack([sig.signal, np.tile(pulse, (12, 1))]).astype(np.float32),
                                 "channel_names": [*sig.channel_names, *names]})
    x = shapes.prepare(rereference(sig, scheme="average"))
    assert np.abs(x.mean(0)).max() < 1e-6
    assert shapes.detect(rereference(apply_filters(sig, configs.filters), scheme="average"), model, configs.thresholds) == []


def test_horizontal_eye_movements_are_not_discharges():
    f = dict.fromkeys(shapes.CHANNELS, 0.0)
    field = lambda **k: [{**f, **k}[c] for c in shapes.CHANNELS]  # noqa: E731
    assert shapes.eye_movement(field(F7=1.0, F8=-.8, FP1=.2, FP2=-.1)) and shapes.eye_movement(field(F7=.7, F8=-1.0))
    assert not shapes.eye_movement(field(F7=1.0, F8=-.3, T3=.8))                # a focus on the left with the usual far pole
    assert not shapes.eye_movement(field(F7=.9, F8=.9, FP1=1.0)) and not shapes.eye_movement(field(T3=1.0, F7=.8, F8=-.8))


def test_places_of_a_long_recording_have_hours(configs, model):
    from neurolens.critical.safety import _periodic_discharges

    e = run(configs, model, add(background(180), train(1.2, 60, 100), 80, 90, "T3", .5))[0]
    late = e.model_copy(update={"t_start": 8795.0, "t_end": 8811.0})
    assert f"начало, мин:с: {int(e.t_start) // 60}:{int(e.t_start) % 60:02d})" in _periodic_discharges([e]).text.ru
    text = _periodic_discharges([late]).text
    assert "начало, ч:мин:с: 2:26:35)" in text.ru and "h:min:s: 2:26:35)" in text.en
