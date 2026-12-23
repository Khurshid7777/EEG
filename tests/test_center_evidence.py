import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("center_evidence", Path(__file__).resolve().parents[1] / "scripts/center_evidence.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)

CH = ce.CHANNELS
FS = 160


def _i(c):
    return CH.index(c)


def test_wilson():
    assert ce.wilson(10, 13)[0] < 0.5 < ce.wilson(11, 13)[0]


def _motor_epochs(rng, n=20, effect=1.0):
    t = np.arange(3 * FS) / FS
    x = rng.normal(0, 1, (2 * n, len(CH), len(t)))
    hands = np.array(["left", "right"] * n)
    for k, h in enumerate(hands):
        for c, active in (("C3", "right"), ("C4", "left")):
            x[k, _i(c)] += (effect if h == active else 2.0) * np.sin(2 * np.pi * 12 * t + rng.uniform(0, 6))
    return x, hands


def test_motor_sign():
    r = ce.motor_subject(*_swap(_motor_epochs(np.random.default_rng(0))))
    assert r["central"] < 0 and abs(r["frontal"]) < abs(r["central"])


def _swap(pair):
    x, hands = pair
    return x, FS, hands, CH


def test_motor_null():
    rng = np.random.default_rng(1)
    wins = [ce.motor_subject(rng.normal(0, 1, (12, len(CH), 160)), FS, np.array(["left", "right"] * 6), CH)["central"] < 0 for _ in range(200)]
    assert 0.4 <= np.mean(wins) <= 0.6


def test_visual_max_is_where_alpha_changes():
    rng = np.random.default_rng(2)
    t = np.arange(2 * FS) / FS
    closed, open_ = (rng.normal(0, 1, (20, len(CH), len(t))) for _ in range(2))
    for c in ("O1", "O2"):
        closed[:, _i(c)] += 3 * np.sin(2 * np.pi * 10 * t)
    z = ce.visual_subject(open_, closed, FS, CH)
    assert max(z, key=z.get) == "occipital" and z["occipital"] > 0


def test_auditory_vertex_is_not_temporal():
    fs, t = 256, np.arange(-0.1, 0.4, 1 / 256)
    x = np.random.default_rng(3).normal(0, 0.5, (150, len(CH), len(t)))
    x[:, _i("Cz")] -= 5 * np.exp(-(((t - 0.1) / 0.02) ** 2))
    z = ce.auditory_subject(x, fs, 0.1, CH)
    assert max(z, key=z.get) == "central"


def _people(n, right, central=-1.0, other=0.0):
    pairs = lambda s, k: {"central": s, **{p: other + 0.01 * (k % 3 - 1) for p in ("frontal", "temporal", "parietal", "occipital")}}
    return [{"subject": f"m{i}", "kind": "eegmmidb", "movement": pairs(central if i < right else 0.5, i),
             "vision": {"occipital": 1.0 if i < right else 0.0, "parietal": 0.5}} for i in range(n)]


def test_assess_needs_share_and_interval():
    a = ce.assess(_people(10, 7))
    assert a["vision"]["share"] == 0.7 and a["vision"]["ci"][0] < 0.5 and a["vision"]["passed"] is False
    assert ce.assess(_people(100, 80))["vision"]["passed"] is True


def test_movement_must_beat_the_other_pairs():
    assert ce.assess(_people(100, 80))["movement"]["passed"] is True
    a = ce.assess(_people(100, 80, other=-1.5))["movement"]
    assert a["share"] == 0.8 and a["passed"] is False


def test_excluded_people_are_listed():
    rows = _people(20, 18) + [{"subject": "x", "kind": "eegmmidb", "movement": None, "movement_why": "few epochs", "vision": None, "vision_why": "short"}]
    a = ce.assess(rows)
    assert a["movement"]["n"] == 20 and a["movement"]["excluded"] == {"x": "few epochs"}


def test_nobody_analysed_does_not_pass():
    a = ce.assess([{"subject": "x", "kind": "ds003061", "hearing": None, "hearing_why": "few sounds"}])
    assert a["hearing"]["n"] == 0 and a["hearing"]["passed"] is False


def test_clean_drops_large_epochs():
    x = np.zeros((3, 2, 100))
    x[1, 0, 50] = 151
    assert list(ce.clean(x)) == [True, False, True]


@pytest.mark.parametrize("ch,zone", [("T3", "temporal"), ("Fz", "frontal")])
def test_zone_means(ch, zone):
    z = ce.zone_means({c: float(c == ch) for c in CH})
    assert max(z, key=z.get) == zone


def test_load_reads_dataset_names_in_microvolts():
    import mne

    names = ["Fc5.", *[{"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}.get(c, c).ljust(4, ".") for c in reversed(CH)]]
    x = np.zeros((len(names), 1600))
    x[names.index("T7..")] = 1e-5 * np.sin(2 * np.pi * 10 * np.arange(1600) / 160)
    sig, fs = ce._load(mne.io.RawArray(x, mne.create_info(names, 160, "eeg"), verbose="error"))
    assert fs == 160 and sig.shape == (19, 1600) and np.argmax(np.ptp(sig, axis=1)) == CH.index("T3")
    assert 15 < np.ptp(sig[CH.index("T3"), 400:1200]) < 21


def test_flat_channel_is_an_error_not_a_number():
    with pytest.raises(ValueError):
        ce.visual_subject(np.zeros((3, 19, 320)), np.ones((3, 19, 320)), FS, CH)


def test_relative_rule_keeps_large_but_steady_signal():
    x = np.random.default_rng(4).normal(0, 100, (10, 2, 300))
    assert not ce.clean(x).any() and ce.clean_relative(x).all()
    x[3, 1, 50] = 5000
    assert list(np.flatnonzero(~ce.clean_relative(x))) == [3]
    assert ce.clean_relative(x[:0]).shape == (0,)
