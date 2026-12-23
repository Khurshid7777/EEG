"""The record score that also reads the signal (increment 153)."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neurolens.contracts.config import ImpressionConfig, SignalScoreConfig
from neurolens.layer5_reasoning.record_signal import ELECTRODES, RecordSignalModel, signal_features

MODEL = Path(__file__).resolve().parents[1] / "configs/models/record_signal_v1.npz"


def _signal(seconds=120, fs=200, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * fs) / fs
    alpha = np.sin(2 * np.pi * 10 * t) * np.linspace(5, 30, len(ELECTRODES))[:, None]
    return alpha + rng.normal(0, 10, (len(ELECTRODES), len(t)))


def _same(a, b, tol=1e-4):
    return all(np.allclose(a[k], b[k], atol=tol) for k in a)


def test_features_ignore_gain_reference_order_and_extra_channels():
    x, names = _signal(), list(ELECTRODES)
    f = signal_features(x, 200, names)
    assert {k: v.shape for k, v in f.items()} == {"spectrum": (847,), "links": (1520,)}
    assert all(np.isfinite(v).all() for v in f.values())
    assert _same(f, signal_features(x * 7, 200, names))
    assert _same(f, signal_features(x + _signal(seed=1)[0], 200, names))                        # another reference
    order = np.random.default_rng(2).permutation(len(names))
    assert _same(f, signal_features(np.vstack([x[order], x[:1]]), 200, [names[i] for i in order] + ["ECG"]))
    new = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    assert _same(f, signal_features(x, 200, [new.get(n, n) for n in names]))


def test_unusable_recordings_are_left_to_the_summary_model():
    x, names = _signal(), list(ELECTRODES)
    assert signal_features(x[1:], 200, names[1:]) is None                                       # an electrode is missing
    flat = x.copy()
    flat[4] = 0.0
    assert signal_features(flat, 200, names) is None                                          # one electrode is flat
    assert signal_features(flat * 0, 200, names) is None
    assert signal_features(x[:, :200 * 50], 200, names) is None                                 # under a minute
    gap = x.copy()
    gap[:, 200 * 40:200 * 52] = 0.0                                                             # a gap in the recording
    f = signal_features(gap, 200, names)
    assert f is not None and all(np.isfinite(v).all() for v in f.values())


def test_frozen_model_gives_a_probability_that_follows_the_summary_score():
    m, f = RecordSignalModel.load(MODEL), signal_features(_signal(), 200, list(ELECTRODES))
    p = [m.probability(q, f, 40.0) for q in (0.02, 0.2, 0.9)]
    assert 0 < p[0] < p[1] < p[2] < 1
    assert m.meta["name"] == "record_signal_v1"
    own = [{"feature": "pdr_hz", "label_ru": "частота ЗДР"}]
    r = [m.reasons(q, f, 40.0, own) for q in (0.001, 0.99)]
    assert own[0] not in r[0] and own[0] in r[1]
    assert all(x["label_ru"] for x in r[0] + r[1])


def test_pipeline_uses_the_signal_score_only_with_age_and_all_electrodes(demo_edf, configs):
    from neurolens.contracts.signal import PatientInfo
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.pipeline.pipeline import Pipeline

    on = SignalScoreConfig(model="configs/models/record_signal_v1.npz", min_age_years=6, threshold=0.3, threshold_by_age=[(18.0, 0.6), (200.0, 0.1)], borderline_logit=0.7,
                           test_specificity=(0.8, 0.74, 0.86, 183), test_sensitivity=(0.84, 0.71, 0.93, 50))
    cfg = replace(configs, impression=configs.impression.model_copy(update={"record_signal": on}))
    pipe = Pipeline(cfg, provider_pref="template", run_ica=False)

    def score(age, drop=()):
        s = ingest(demo_edf, patient=PatientInfo(age_years=age))
        keep = [i for i, n in enumerate(s.channel_names) if n not in drop]
        s = s.model_copy(update={"signal": np.ascontiguousarray(s.signal[keep]), "channel_names": [s.channel_names[i] for i in keep]})
        s = s.with_signal(np.tile(s.signal, 1 + int(90 // s.duration_s)))
        out = pipe.analyze_signal(s.model_copy(update={"context": s.context.model_copy(update={"recording_setting": "routine"})}))
        return out.result_json["record_score"], out.report.impression

    r, text = score(40.0)
    assert (r["model"], r["threshold"]) == ("record_signal_v1", 0.1)
    assert "0.80 (95% ДИ 0.74–0.86, n = 183)" in text.ru and "0.84" in text.uz and "0.84" in text.en
    assert score(10.0)[0]["threshold"] == 0.6
    assert score(5.0)[0]["model"] == "record_gbm_v2"                                             # not tested under 6 years
    r, text = score(None)
    assert r["model"] == "record_gbm_v2_noage" and "183" not in text.ru
    r, text = score(40.0, drop=("Pz",))
    assert r["model"] == "record_gbm_v2" and r["threshold"] == configs.impression.threshold_for(40.0) and "183" not in text.ru


def test_signal_score_is_off_without_its_section():
    assert ImpressionConfig().record_signal is None
    with pytest.raises(ValueError):
        SignalScoreConfig(model="x", threshold=1.5)


def test_working_settings_use_the_tested_model(configs):
    s = configs.impression.record_signal
    assert MODEL.samefile(configs.ml_model_path(s.model)) and s.min_age_years == 6
    assert configs.impression.for_signal_score().threshold_for(30.0) == dict(s.threshold_by_age)[60.0]
    assert configs.impression.threshold_for(30.0) == dict(configs.impression.record_threshold_by_age)[60.0]
