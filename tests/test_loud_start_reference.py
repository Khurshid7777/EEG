"""Increment 186: when the beginning is loud, the seizure model also looks with the quieter of the first 30 s
and the first 5 min as the usual amplitude; what only that finds is yellow, never red."""
from types import SimpleNamespace

import numpy as np

from neurolens.contracts.events import DetectionResult
from neurolens.critical.safety import scan_critical_findings, scan_review_findings
from neurolens.layer4_detect import ml_ictal as M
from neurolens.pipeline import Pipeline
from neurolens.pipeline.pipeline import LOUD_START


def feats(gain, n=600, ch=19):
    rng = np.random.default_rng(3)
    rms = 10 * np.exp(rng.normal(0, 0.1, (n, ch)))
    rms[:25] *= gain
    return SimpleNamespace(epoch_rms=rms, epoch_band_conc=rng.random((n, ch)), epoch_domfreq=5 + rng.random((n, ch)),
                           epoch_relpow={b: rng.random((n, ch)) for b in ("delta", "theta", "alpha", "beta", "gamma")})


Z = M.FEATURE_NAMES.index("z_top3")


def test_an_even_beginning_changes_nothing_at_all():
    f = feats(1.0)
    assert np.array_equal(M.featurize(f, loud_start=1.3), M.featurize(f))


def test_after_a_loud_beginning_the_rest_no_longer_looks_quiet():
    f = feats(3.0)
    before, after, even = (x[60:200, Z].mean() for x in (M.featurize(f), M.featurize(f, loud_start=1.3), M.featurize(feats(1.0))))
    assert before < even - 0.4 and abs(after - even) < 0.15


class LouderThanUsual:
    """A stand-in model: a seizure wherever the amplitude is above the usual one."""
    meta = {}

    def predict_proba(self, X):
        return np.where(X[:, Z] > 0.5, 0.95, 0.0)


def found(gain, cfg, n=600, seizures=((300, 340, 2.2),)):
    f = feats(gain, n)
    for a, b, k in seizures:
        f.epoch_rms[a:b] *= k
    f.epoch_times = np.arange(n)
    f.eeg_channels = [str(i) for i in range(19)]
    return M.MLIctalDetector(LouderThanUsual(), cfg).detect(None, f, None)


ON, OFF = M.MLDetectorConfig(threshold=0.3, min_epochs=15, loud_start=1.3), M.MLDetectorConfig(threshold=0.3, min_epochs=15)


def test_a_seizure_hidden_by_a_loud_beginning_is_added_for_review_only():
    assert found(4.0, OFF, seizures=((60, 100, 2.2),)) == []
    start, e = found(4.0, ON, seizures=((60, 100, 2.2),))
    assert start.t_start < 5 and start.metadata["loud_start"]            # the loud beginning may itself be a seizure
    assert e.metadata["loud_start"] is True and e.metadata["review_candidate"] and 55 <= e.t_start <= 70
    for thr in (0.8, None):                                             # 0.95, and still not red; also in intensive care
        d = DetectionResult(events=[e])
        assert scan_critical_findings(d, candidate_min_probability=thr) == []
        assert [f.code for f in scan_review_findings(d, thr)] == ["seizure_review"]


def test_the_old_events_stay_as_they_were():
    both = ((60, 100, 2.2), (400, 440, 12.0))
    old, new = found(4.0, OFF, seizures=both), found(4.0, ON, seizures=both)
    assert len(old) == 1 and [e for e in new if not e.metadata.get("loud_start")] == old
    assert [round(e.t_start, -1) for e in new] == [0, 60, 400]
    assert found(1.0, ON) == found(1.0, OFF) != []                      # an even beginning


def test_long_recordings_are_left_alone():
    assert found(4.0, ON, 3000, ((60, 100, 2.2),)) == []


def test_it_is_on_for_finished_recordings_of_adults_and_off_for_newborns():
    p = Pipeline(provider_pref="deterministic")
    assert p._ml_detector.cfg.loud_start == LOUD_START == 1.3
    assert M.MLDetectorConfig().loud_start is None
