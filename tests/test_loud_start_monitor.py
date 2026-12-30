"""Increment 188: the monitor corrects the usual amplitude when it becomes clear that the first 30 s were loud. It never looks ahead."""
import numpy as np

from neurolens.layer4_detect import ml_ictal as M
from test_loud_start_reference import Z, feats


def stream(f, step=5, **kw):
    s, n, out = M.StreamingFeaturizer(**kw), len(f.epoch_rms), []
    for a in range(0, n, step):
        b = slice(a, a + step)
        out.append(s.push(f.epoch_rms[b], f.epoch_band_conc[b], f.epoch_domfreq[b], {k: v[b] for k, v in f.epoch_relpow.items()}))
    return np.vstack(out)


def test_off_or_with_an_even_beginning_nothing_changes():
    f = feats(1.0)
    assert np.array_equal(stream(f, loud_start=1.3), stream(f))
    assert np.array_equal(stream(feats(3.0)), stream(feats(3.0), loud_start=None))


def test_a_minute_after_a_loud_beginning_the_reference_is_right_again():
    now, new, even = stream(feats(3.0))[:, Z], stream(feats(3.0), loud_start=1.3)[:, Z], stream(feats(1.0))[:, Z]
    assert now[70:200].mean() < even[70:200].mean() - 0.4 and abs(new[70:200].mean() - even[70:200].mean()) < 0.15
    assert np.array_equal(now[:45], new[:45])                      # nothing can be known yet


def test_the_result_does_not_depend_on_the_size_of_the_portions_nor_on_the_future():
    f = feats(3.0)
    a = stream(f, 1, loud_start=1.3)
    assert np.allclose(a, stream(f, 7, loud_start=1.3)) and np.allclose(a, stream(f, 600, loud_start=1.3))
    g = feats(3.0)
    g.epoch_rms[200:] *= 5
    assert np.array_equal(stream(g, 1, loud_start=1.3)[:200], a[:200])


def test_a_seizure_after_five_minutes_of_quiet_does_not_move_it():
    f = feats(1.0)
    f.epoch_rms[320:400] *= 4
    assert np.array_equal(stream(f, loud_start=1.3), stream(f))


def test_it_is_on_in_the_monitor_of_adults_and_off_for_newborns():
    from neurolens.contracts.signal import PatientInfo
    from neurolens.pipeline.pipeline import LOUD_START
    from neurolens.realtime.monitor import RealtimeMonitor

    assert RealtimeMonitor()._ml._feat.loud_start == LOUD_START
    baby = RealtimeMonitor(patient=PatientInfo(postmenstrual_age_weeks=40.0))
    assert baby._ml is None or getattr(baby._ml._feat, "_v1", baby._ml._feat).loud_start is None
