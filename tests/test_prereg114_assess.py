"""Synthetic tests of the increment-114 assessment (no real data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg114_multivariate as r  # noqa: E402

KEYS = r.ALL


def gen(n, seed, sd_noise=0.05, shared=0.1, shift=0.0, variant="s60", with_pairs=True):
    """Persons x 3 sessions: person offset + shared session factor (all cells) + independent noise.  Rows: N_EC pairs and C pairs (alpha-posterior shift)."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n + 1):
        off = {k: rng.normal(0, 0.3) for k in KEYS}
        ses = {}
        for s in (1, 2, 3):
            g = rng.normal(0, shared)
            ses[s] = {k: off[k] + g + rng.normal(0, sd_noise) for k in KEYS}
        for i, j in ((1, 2), (1, 3), (2, 3)):
            cells = [{"region": k[0], "side": k[1], "band": k[2], "a": ses[i][k], "b": ses[j][k], "d_log10": ses[j][k] - ses[i][k]} for k in KEYS]
            rows.append({"sub": p, "kind": "N_EC", "variant": variant, "i": i, "j": j, "cells": cells})
        g = rng.normal(0, shared)
        eo = {k: ses[1][k] + g + rng.normal(0, sd_noise) + (shift if (k[0] in r.POST and k[2] == "alpha") else 0.0) for k in KEYS}
        cells = [{"region": k[0], "side": k[1], "band": k[2], "a": ses[1][k], "b": eo[k], "d_log10": eo[k] - ses[1][k]} for k in KEYS]
        rows.append({"sub": p, "kind": "C", "variant": variant, "i": 1, "j": 1, "cells": cells})
    return rows


def test_threshold_matches_hotelling_form_and_decisions_with_clean_effect():
    assert 20 < r.threshold(10, 120) < 22
    ds = gen(60, 1, shift=-0.3) + gen(60, 1, shift=-0.3, variant="full")
    cog = gen(29, 2, shift=-0.3)
    d902 = gen(40, 3, shift=-0.3, variant="full")
    res = r.assess(cog, ds, d902)
    assert res["integrity"]["ds004148_s60"] == 0
    assert res["M1"]["ok"] and res["M2"]["ok"] and res["decision_60s"] == "multivariate_flag"
    assert res["decision_300s"] == "multivariate_flag_300s"


def test_scale_only_when_no_sensitivity_and_not_introduced_when_coverage_fails():
    ds = gen(60, 1, shift=0.0) + gen(60, 1, shift=0.0, variant="full")
    res = r.assess(gen(29, 2, shift=0.0), ds, gen(40, 3, variant="full"))
    assert res["M1"]["ok"] and not res["M2"]["ok"] and res["decision_60s"] == "scale_only"
    res = r.assess(gen(29, 2, sd_noise=0.2, shift=-0.3), ds, gen(40, 3, variant="full"))     # noisier external lab -> too many false flags
    assert not res["M1"]["ok"] and res["decision_60s"] == "not_introduced"


def test_few_participants_not_evaluable():
    ds = gen(60, 1, shift=-0.3) + gen(60, 1, shift=-0.3, variant="full")
    res = r.assess(gen(8, 2, shift=-0.3), ds, gen(8, 3, variant="full"))
    assert res["M2"]["evaluable"] is False and res["decision_60s"] in ("scale_only", "not_introduced")
