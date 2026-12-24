"""Increment 155 (D205): on routine EEG a heartbeat or a few seconds of sharp waves is not a critical periodic pattern."""
import re

import numpy as np
import pytest

from conftest import CH21, LEFT_CH, build_signal, sharp_train
from neurolens.contracts.events import AcnsModifiers, DetectionResult, Event
from neurolens.contracts.signal import PatientInfo
from neurolens.critical.safety import scan_critical_findings, scan_review_findings
from neurolens.layer2_preprocess.filters import apply_filters
from neurolens.layer3_features.feature_set import compute_features
from neurolens.layer4_detect.periodic import PeriodicPatternDetector, _discharge_width_ms
from neurolens.pipeline.pipeline import mark_routine_periodic_doubt

FS = 256.0


def pd(run=30.0, width=80.0, hyp=None, code="lpds", iic=True, f=1.6):
    m = {"longest_run_s": run, "discharge_width_ms": width, **({"artifact_hypothesis": hyp} if hyp else {})}
    return Event(code=code, label_ru=code, label_uz=code, group="periodic", t_start=0, t_end=600, confidence=0.7,
                 acns=AcnsModifiers(frequency_hz=f, iic=iic), metadata=m)


def marks(configs, *events, duration=1200.0, **patient):
    d = DetectionResult(events=list(events))
    mark_routine_periodic_doubt(d, duration, PatientInfo(**(patient or {"age_years": 40})), configs.thresholds)
    return [e.metadata.get("periodic_doubt") for e in d.events], [f.code for f in scan_critical_findings(d)], [f.code for f in scan_review_findings(d)], d


def test_a_real_looking_pattern_stays_critical(configs):
    assert marks(configs, pd())[:3] == ([None], ["iic_lpds"], [])
    assert marks(configs, pd(run=10.0))[1] == ["iic_lpds"]                               # exactly 10 s is long enough
    assert marks(configs, pd(hyp="ocular"))[1] == ["iic_lpds"]                           # frontal maximum alone is no excuse
    assert marks(configs, pd(hyp="ecg", width=90.0))[1] == ["iic_lpds"]                  # regular, but too wide for a heartbeat
    assert marks(configs, pd(hyp="ecg", width=None))[1] == ["iic_lpds"]                  # shape unknown
    assert marks(configs, pd(width=30.0))[1] == ["iic_lpds"]                             # narrow, but not at a heart rate


def test_heartbeat_and_short_runs_are_yellow_with_the_reason(configs):
    doubt, red, yellow, d = marks(configs, pd(hyp="ecg", width=25.0))
    assert (doubt, red, yellow) == (["heartbeat"], [], ["periodic_review"])
    assert "удары сердца" in scan_review_findings(d)[0].text.ru
    doubt, red, yellow, d = marks(configs, pd(run=2.4))
    assert (doubt, red, yellow) == (["brief"], [], ["periodic_review"])
    text = scan_review_findings(d)[0].text
    assert "2 с" in text.ru
    for t in (text.uz, text.en):
        assert re.findall(r"\d+(?:\.\d+)?", t) == re.findall(r"\d+(?:\.\d+)?", text.ru)
    assert marks(configs, pd(run=2.4, iic=False))[1:3] == ([], [])                       # never was critical: only in the event list


def test_long_recordings_and_neonates_are_not_softened(configs):
    assert marks(configs, pd(run=2.4), duration=7200.0)[:2] == ([None], ["iic_lpds"])
    assert marks(configs, pd(run=2.4), postmenstrual_age_weeks=40)[0] == [None]


@pytest.mark.parametrize("width", [25, 60, 100])
def test_width_of_the_average_discharge(width):
    rng, t = np.random.default_rng(0), np.arange(int(60 * FS)) / FS
    times = np.arange(2, 58, 0.8) + rng.normal(0, 0.01, 70)
    wave = sum(np.exp(-(t - q) ** 2 / 2 / (width / 2355) ** 2) for q in times)
    x = np.array([g * 80 * wave for g in (1, .8, .3, 0, 0, -.2)]) + rng.normal(0, 4, (6, t.size))
    assert _discharge_width_ms(x, FS, times) == pytest.approx(width, rel=0.25)


def test_two_short_runs_minutes_apart_are_not_one_long_pattern(configs):
    rng, n = np.random.default_rng(3), int(FS * 300)
    t = np.arange(n) / FS
    right = [c for c in CH21 if c[-1] in "2468"]
    data = {c: 6 * rng.standard_normal(n) + (sharp_train(t, FS, 2.0, 70.0, t0=20.0, t1=24.0) if c in LEFT_CH else 0)
            + (sharp_train(t, FS, 2.0, 70.0, t0=250.0, t1=254.0) if c in right else 0) for c in CH21}
    s = apply_filters(build_signal(data, FS), configs.filters)
    e = PeriodicPatternDetector().detect(s, compute_features(s, configs.filters), configs.thresholds)[0]
    assert e.t_end - e.t_start > 200 and e.metadata["longest_run_s"] < 5


def test_doubtful_pattern_is_not_an_urgent_finding_of_the_case_page(configs):
    from neurolens.outputs.case_dictionary import load_dictionary
    from neurolens.outputs.case_model import build_case

    def case(e):
        r = {"recording": {"patient": {"age_years": 40}, "duration_s": 1200.0, "context": {}, "quality": {"flags": []}},
             "events": [e.model_dump(mode="json")], "report": {"impression": {"ru": "x", "uz": "x"}}}
        c = build_case(r, load_dictionary(), configs.thresholds)
        return [f["code"] for f in c["findings"]], [f["code"] for f in c["minor"]]

    assert case(pd()) == (["lpds"], [])
    strong = pd().model_copy(update={"code": "focal_slowing", "group": "background", "confidence": 0.95})
    r = {"recording": {"patient": {"age_years": 40}, "duration_s": 1200.0, "context": {}, "quality": {"flags": []}},
         "events": [strong.model_dump(mode="json"), pd().model_dump(mode="json")], "report": {"impression": {"ru": "x", "uz": "x"}}}
    first = build_case(r, load_dictionary(), configs.thresholds)["findings"][0]
    assert first["code"] == "lpds" and first["focal_evidence"]      # a pattern that passed the check stays on top
    assert case(marks(configs, pd(hyp="ecg", width=25.0))[3].events[0]) == ([], ["lpds"])


def test_a_heartbeat_does_not_support_a_symptom():
    from neurolens.layer5_reasoning.clinico_eeg import clinico_eeg

    e = {"code": "lpds", "conf": 0.7, "where": [{"ch": "T3", "region": "temporal", "side": "L"}]}
    assert clinico_eeg(["афазия"], [e])["rows"][0]["verdict"] == "supports"
    assert clinico_eeg(["афазия"], [{**e, "periodic_doubt": "heartbeat"}])["rows"][0]["verdict"] == "weak"


@pytest.mark.parametrize("event,word", [(pd(hyp="ecg", width=25.0), "ЭКГ"), (pd(run=2.4), "10 с")])
def test_the_card_of_a_doubtful_pattern_does_not_ask_for_urgent_imaging(configs, event, word):
    from neurolens.outputs.case_dictionary import load_dictionary
    from neurolens.outputs.case_model import build_case

    e = marks(configs, event.model_copy(deep=True))[3].events[0]
    r = {"recording": {"patient": {"age_years": 40}, "duration_s": 1200.0, "context": {}, "quality": {"flags": []}},
         "events": [e.model_dump(mode="json")], "report": {"impression": {"ru": "x", "uz": "x"}}}
    f = build_case(r, load_dictionary(), configs.thresholds)["minor"][0]
    assert not f["urgent"] and word in f["entry"]["plain"]["ru"] + f["entry"]["ask_neurologist"]["ru"]
    for g in ("ru", "uz", "en"):
        assert f["entry"]["ask_neurologist"][g] and f["entry"]["plain"][g]
    assert "Срочно" not in f["entry"]["ask_neurologist"]["ru"]
    assert "Срочно" in load_dictionary()["entries"]["lpds"]["ask_neurologist"]["ru"]                 # the dictionary itself is unchanged
