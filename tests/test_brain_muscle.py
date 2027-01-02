"""Increment 232: the measuring of brain and muscle finds what was put in and nothing where nothing is."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import assess_brain_muscle as bm  # noqa: E402


def made(tmp_path, drop, linked=False, n=30, seed=1, rough=0):
    """A file of the same form: a 12 per second rhythm over C3 that weakens 0.4 s before the muscle; the muscle starts 0.6 s after the light."""
    from scipy.io import savemat

    rng = np.random.default_rng(seed)
    names = ["C3", "C4", *bm.NEAR["C3"], *bm.NEAR["C4"]]
    win = []
    for q in range(n):
        t, tm = np.arange(0, 9, 1 / 500), np.arange(0, 9, 1 / 4000)
        eeg = rng.normal(0, 2, (len(t), 10))
        gain = np.where((t > 2.2) & (t < 4.5), np.sqrt(1 - drop), 1)
        eeg[:, 0] += 12 * gain * np.sin(2 * np.pi * 12 * t + rng.uniform(0, 6))
        eeg[:, 1] += 12 * np.sin(2 * np.pi * 12 * t + rng.uniform(0, 6))
        ph = rng.uniform(0, 6)
        eeg[:, 0] += 3 * np.sin(2 * np.pi * 22 * t + ph)
        emg = rng.normal(0, 1, (len(tm), 5)) * np.where(tm > 2.6, 8, 1)[:, None]
        emg[:, 4] *= 1 + .6 * np.sin(2 * np.pi * 22 * tm + (ph if linked else rng.uniform(0, 6)))
        if q < rough:
            eeg[1200:1400, 0] += 400 * np.sin(2 * np.pi * 15 * t[1200:1400])
        win.append({"eeg": eeg, "emg": emg, "LEDon": 2.0, "LEDoff": 7.0})
    dt = np.dtype([(k, object) for k in ("eeg", "emg", "LEDon", "LEDoff")])
    f = tmp_path / f"w{drop}{linked}{rough}.mat"
    savemat(f, {"ws": {"participant": 2, "names": {"eeg": np.array(names, object)}, "win": np.array([tuple(w[k] for k in dt.names) for w in win], dt)}})
    return bm.person([f])


def test_a_weakened_rhythm_and_the_start_of_the_muscle_are_found(tmp_path):
    r = made(tmp_path, .5)
    assert r["trials"] == r["seen"] == 30 and abs(r["late"] - .6) < .04
    assert -.55 < r["c3"] < -.3 and abs(r["c4"]) < .08 and r["before"] < -.3


def test_nothing_is_found_where_nothing_is(tmp_path):
    r = made(tmp_path, 0)
    assert abs(r["c3"]) < .08 and abs(r["before"]) < .08


def test_the_link_of_cortex_and_muscle_is_found_only_when_it_is_there(tmp_path):
    yes, no = made(tmp_path, 0, True), made(tmp_path, 0, False, seed=3)
    assert yes["coh"] > yes["limit"] * 2 and no["coh"] < no["limit"] * 1.3


def test_the_person_shown_is_the_usual_one_not_the_best():
    rows = [{"person": p, "c3": c, "c4": 0, "before": c / 2, "coh": 1, "limit": 2, "trials": 1, "seen": 1} for p, c in ((1, -.9), (2, -.1), (3, -.3), (4, -.52))]
    g = bm.group(rows)
    assert g["n"] == 3 and g["shown"] == 3 and g["h1"] == 3 and g["h3"] == 3 and g["h4"] == 0


def test_a_rough_trial_is_left_out(tmp_path):
    r = made(tmp_path, .5, rough=3)
    assert r["trials"] == 27 and r["seen"] == 30 and -.55 < r["c3"] < -.3
