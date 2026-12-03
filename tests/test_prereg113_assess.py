"""Synthetic tests of the increment-113 assessment (no real data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg113_between_session as r  # noqa: E402

REG = ["frontal", "central", "temporal", "parietal", "occipital"]
BANDS = ["delta", "theta", "alpha", "beta", "sigma"]


def values(rng, n, sd_between, sd_within, eyes_shift=0.0):
    """participant -> session -> key -> value; same person offset + session noise."""
    ks = [(g, s, b) for g in REG for s in "LR" for b in BANDS]
    off = {(p, k): rng.normal(0, sd_between) for p in range(1, n + 1) for k in ks}
    return ks, {p: {s: {k: off[(p, k)] + rng.normal(0, sd_within) for k in ks} for s in (1, 2, 3)} for p in range(1, n + 1)}


def rows_from(vals, ks, rng, eo_shift, variant="s60"):
    rows = []
    for p, S in vals.items():
        for i, j in ((1, 2), (1, 3), (2, 3)):
            cells = [{"region": g, "side": s, "band": b, "a": S[i][(g, s, b)], "b": S[j][(g, s, b)], "d_log10": S[j][(g, s, b)] - S[i][(g, s, b)]} for g, s, b in ks]
            rows.append({"sub": p, "kind": "N_EC", "variant": variant, "i": i, "j": j, "cells": cells})
        eo = {k: S[1][k] + (eo_shift if (k[0] in r.POST and k[2] == "alpha") else 0.0) + rng.normal(0, 0.02) for k in ks}
        cells = [{"region": g, "side": s, "band": b, "a": S[1][(g, s, b)], "b": eo[(g, s, b)], "d_log10": eo[(g, s, b)] - S[1][(g, s, b)]} for g, s, b in ks]
        rows.append({"sub": p, "kind": "C", "variant": variant, "i": 1, "j": 1, "cells": cells})
    return rows


def test_sd_icc_and_decision_with_stable_reference():
    rng = np.random.default_rng(0)
    ks, v1 = values(rng, 60, 0.3, 0.05)
    _, v2 = values(rng, 29, 0.3, 0.05)
    ds = rows_from(v1, ks, rng, -0.4) + rows_from(v1, ks, rng, -0.4, variant="full")
    cog = rows_from(v2, ks, rng, -0.4, variant="full")
    res = r.assess(cog, ds)
    assert res["integrity"]["inconsistent_session_values_ds004148"] == 0
    med = res["R3"]["sd_w_median_by_band"]["alpha"]
    assert 0.04 < med < 0.06 and res["R3"]["icc_median_by_band"]["alpha"] > 0.9
    assert res["R1"]["ok"] and res["R2"]["ok"] and res["decision"] == "reliable_change_reference"


def test_no_reference_when_other_lab_is_much_noisier():
    rng = np.random.default_rng(1)
    ks, v1 = values(rng, 60, 0.3, 0.05)
    _, v2 = values(rng, 29, 0.3, 0.20)           # noisier external sessions -> RCI too narrow -> poor coverage
    res = r.assess(rows_from(v2, ks, rng, -0.4), rows_from(v1, ks, rng, -0.4) + rows_from(v1, ks, rng, -0.4, variant="full"))
    assert not res["R1"]["ok"] and res["decision"] == "no_reference"


def test_sensitivity_not_evaluable_with_few_participants():
    rng = np.random.default_rng(2)
    ks, v1 = values(rng, 60, 0.3, 0.05)
    _, v2 = values(rng, 8, 0.3, 0.05)
    res = r.assess(rows_from(v2, ks, rng, -0.4), rows_from(v1, ks, rng, -0.4) + rows_from(v1, ks, rng, -0.4, variant="full"))
    assert res["R2"]["evaluable"] is False and res["decision"] == "variability_band_only"
