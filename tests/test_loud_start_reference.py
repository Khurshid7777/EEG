"""Increment 186: when the beginning is loud, the seizure model takes the usual amplitude from the quieter of the first 30 s and the first 5 min."""
from types import SimpleNamespace

import numpy as np

from neurolens.layer4_detect import ml_ictal as M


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


def test_the_detector_uses_it_only_on_routine_length():
    class Spy:
        meta = {}

        def predict_proba(self, X):
            self.z = X[60:200, Z].mean()
            return np.zeros(len(X))

    def z(n, cfg):
        s, f = Spy(), feats(3.0, n)
        f.epoch_times = np.arange(n)
        M.MLIctalDetector(s, cfg).detect(None, f, None)
        return s.z

    on = M.MLDetectorConfig(loud_start=1.3)
    assert z(600, on) > z(600, M.MLDetectorConfig()) + 0.4              # off by default (newborns, the monitor)
    assert z(3000, on) == z(3000, M.MLDetectorConfig())
