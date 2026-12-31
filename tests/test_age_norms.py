"""Increment 208: how far the rhythms of each region are from healthy adults of the same age. Synthetic checks of the arithmetic."""
import numpy as np
import pytest

from neurolens.layer3_features.age_norms import BANDS, CELLS, cell_values, fit, outside, zscores


def series(rel, artefact=None, bad=None):
    n = len(next(iter(rel.values()))[0])
    return {"channels": ["O1", "O2", "Cz"], "rel": rel, "artefact": artefact or [False] * n, "bad_windows_by_channel": bad or {}}


def test_values_skip_artefacts_bad_channels_and_the_midline():
    n = 14
    r = {b: [[.25] * n, [.25] * n, [.9] * n] for b in BANDS}
    r["alpha"][0] = [.5] * 12 + [.99, .99]
    s = series(r, artefact=[False] * 13 + [True], bad={"O1": [12]})
    v = cell_values(s)
    assert v["occipital|L|alpha"] == pytest.approx(0.0) and v["occipital|R|alpha"] == pytest.approx(np.log(.25 / .75))
    assert not any(k.startswith("frontal") for k in v)
    assert cell_values(series({b: [[.25] * 11] * 3 for b in BANDS})) == {}                     # less than two minutes


def test_norm_follows_the_age_and_the_corridor_holds():
    rng = np.random.default_rng(0)
    age = rng.uniform(18, 80, 3000)
    key = "occipital|L|alpha"
    rows = [{key: float(1 - .02 * a + rng.normal(0, .5))} for a in age]
    m = fit(age, rows)
    assert zscores(m, 30, {key: 1 - .6})[key] == pytest.approx(0, abs=.15) and zscores(m, 70, {key: 1 - 1.4})[key] == pytest.approx(0, abs=.2)
    new = [{key: float(1 - .02 * a + rng.normal(0, .5))} for a in age]
    share = np.nanmean([outside(zscores(m, a, r)) for a, r in zip(age, new)])          # the very ends of the age range get no answer
    assert .035 < share < .065


def test_no_answer_outside_the_ages_of_the_norm():
    age = np.linspace(20, 60, 400)
    m = fit(age, [{"central|L|theta": 0.0 + .1 * (i % 5)} for i in range(400)])
    assert zscores(m, 12, {"central|L|theta": 0}) == {} and zscores(m, 85, {"central|L|theta": 0}) == {}
    assert zscores(m, 40, {"frontal|L|theta": 0}) == {}


def test_cells():
    assert len(CELLS) == 10 and CELLS["temporal|R"] == ("T4", "T6") and CELLS["frontal|L"] == ("Fp1", "F3", "F7")
