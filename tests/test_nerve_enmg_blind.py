"""Increment 216: what the blind check of ENMG showed (docs/increment216_protocol.md). Own numbers, not the blind people."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_enmg as enmg  # noqa: E402
from assess_enmg_panel import count, read  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
H = enmg.HEALTHY
n = lambda s, **k: {f"needle.{m}|{s}": v for m, v in k.items()}  # noqa: E731


def texts(*asks):
    return [[(p["text"], p["id"], p["sure"]) for p in r["places"]] for r in read([{"v": {**H, **a}} for a in asks])]


def test_spared_feeling_means_root_before_nerve():
    c7 = n("L", triceps="neuro", wrist_ext="neuro", fing_ext="fresh", biceps="ok", deltoid="ok", thenar="ok")
    a, b = texts(c7, {**c7, "radial.samp|L": 5})
    assert a[0][1] == "C7|L" and b[0][1].startswith("radial")


def test_plexus_of_the_arm_and_of_the_leg():
    lower, upper, leg = texts({"median.amp|R": 2, "ulnar.amp|R": 5, "ulnar.samp|R": 8, **n("R", thenar="neuro", interossei="neuro", fing_ext="neuro", triceps="ok", biceps="ok")},
                              {"radial.samp|L": 9, "median.samp|L": 14, **n("L", deltoid="neuro", biceps="neuro", wrist_ext="neuro", triceps="ok", interossei="ok")},
                              {"sural.samp|L": 2, "fibular.samp|L": 2, "fibular.amp|L": 1, **n("L", quadriceps="neuro", iliopsoas="neuro", tibialis="neuro", gluteus="neuro", calf="neuro")})
    assert lower[0][:2] == ("plexus", "plexus|R") and not lower[0][2] and not any(p[2] for p in lower)
    assert upper[0][0] == "plexus" and leg[0][:2] == ("plexleg", "plexleg|L")


def test_ulnar_at_the_elbow_stays_ulnar():
    r = texts({**enmg.presets()["elbow"]["v"], **n("L", interossei="neuro", fing_ext="ok", thenar="ok")})[0]
    assert r[0][0] == "ulnar"


def test_several_roots_when_feeling_is_spared():
    r = texts({**n("R", calf="neuro", tibialis="neuro", gluteus="neuro", quadriceps="ok"), **n("L", calf="neuro", quadriceps="neuro")})[0]
    assert r[0][0] == "roots" and not r[0][2]


def test_a_fresh_motor_loss_is_not_motor_neurons():
    low = {f"{k}.amp|{s}": .8 for k in ("median", "ulnar", "fibular", "tibial") for s in "LR"}
    needle = {**n("R", tibialis="neuro", interossei="neuro", deltoid="neuro")}
    old, new, fast = texts({**low, **needle}, {**low, **needle, "recent": "yes"}, {**low, "rising": "yes"})
    assert old[0][0] == "neuron" and new[0][0] == fast[0][0] == "acute" and not new[0][2]


def test_several_separate_nerves():
    r = texts({"ulnar.amp|L": 1, "ulnar.samp|L": 3, "fibular.amp|R": .3, "fibular.samp|R": 0, "sural.samp|R": 2, "median.samp|L": 10})[0]
    assert r[0][0] == "multi" and not r[0][2]


def test_long_muscle_answer_in_a_muscle_disease():
    k = {f"{a}.{b}|{s}": v for a in ("median", "ulnar", "fibular", "tibial") for s in "LR" for b, v in (("amp", 1.2), ("dur", 12))}
    with_needle, without = texts({**k, **n("R", deltoid="myo", quadriceps="myo")}, k)
    assert with_needle[0][0] == "muscle" and not any(p[0] == "sheath" for p in with_needle) and without[0][0] == "sheath"


def test_transmission_comes_first():
    r = texts({"median.amp|R": 2.5, "ulnar.amp|R": 3, "rns.face": 15, **n("R", deltoid="myo", biceps="myo")})[0]
    assert r[0][0] == "junction" and not any(p[2] for p in r[1:])


def test_comparison_of_two_nerves_does_not_need_the_distance():
    v = {"median.ring|L": .9, "median.palm|L": .7}
    a, b = texts({**v, "dist": "no"}, {**v, "dist": "yes"})
    assert a[0][1] == b[0][1] == "median|L"


def test_blind_sets_stay_as_measured_and_the_page_says_it():
    """The second set missed the limit of 75%; the page tells the reader (docs/increment216_report.md)."""
    for i, right, caught in ((1, 48, 8), (2, 38, 9)):
        c = json.loads((ROOT / f"scripts/nerve_enmg_cases{i}.json").read_text(encoding="utf-8"))
        r = count(c, read(c))
        assert len(r["right"]) >= right and not r["falsely_normal"] and r["urgent"] - len(r["missed"]) >= caught and not r["extra"], r
    page = (ROOT / "scripts/nerve_page.html").read_text(encoding="utf-8")
    assert "На 52 придуманных больных" in page and "верным у 38" in page


def test_old_age_and_cold_take_certainty_away():
    old, cold, warm = texts({"age": 76, "sural.samp|R": 3}, {"sural.samp|L": 2, "sural.samp|R": 2, "fibular.amp|L": 1, "fibular.cv|L": 38, "temp_foot": 27}, {"sural.samp|L": 2, "sural.samp|R": 2, "fibular.amp|L": 1})
    assert old == [] and cold[0][0] == "poly" and not cold[0][2] and warm[0][2]


def test_a_slow_place_on_a_cold_limb_is_not_normal():
    """Seen on the first printed sheet: 28 m/s at the knee of a cold foot stood among the normal values."""
    v = {**H, "fibular.cve|R": 28, "temp_foot": 28}
    cold, unknown, warm = read([{"v": v}, {"v": {k: x for k, x in v.items() if k != "temp_foot"}}, {"v": {**v, "temp_foot": 32}}])
    for r in (cold, unknown):
        assert not any(x.startswith("Измеренное в норме") for x in r["notes"]) and any("Замедление не учтено" in x for x in r["notes"]), r
    assert warm["places"][0]["id"] == "fibular|R"
