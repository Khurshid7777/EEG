"""Synthetic tests of the increment-111 assessment logic (no COG-BCI data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_cogbci_prereg111 as r  # noqa: E402

REG = ["frontal", "central", "temporal", "parietal", "occipital"]
BANDS = ["delta", "theta", "alpha", "beta", "sigma"]


def cells(rng, d_post=0.0, noise=0.02):
    out = []
    for reg in REG:
        for side in "LR":
            for b in BANDS:
                d = float(rng.normal(0, noise))
                if reg in r.POST and b == "alpha":
                    d += d_post
                out.append({"region": reg, "side": side, "band": b, "d_log10": d, "drift": 0.03})
    return out


def rows_for(null_noise, c_shift, n=12, seed=1):
    rng = np.random.default_rng(seed); rows = []
    for s in range(1, n + 1):
        for k in range(3):
            rows.append({"sub": s, "kind": "N_EC", "cells": cells(rng, 0.0, null_noise)})
            rows.append({"sub": s, "kind": "C", "cells": cells(rng, c_shift, null_noise)})
    return rows


def test_confirmed_when_null_is_quiet_and_eyes_effect_is_large():
    res = r.assess(rows_for(0.01, -0.3))
    assert res["primary"]["decision"] == "confirmed" and res["primary"]["H1"]["ok"] and res["primary"]["H3"]["ok"]


def test_unspecific_when_null_variability_exceeds_drift():
    res = r.assess(rows_for(0.12, -0.4))
    p = res["primary"]
    assert not p["H1"]["ok"] and p["decision"] == "sensitive_but_unspecific"
    assert res["H4"]["H4a"]["mean_coverage"] > 0.85 and res["H4"]["q95_corridor_ok"]


def test_not_confirmed_without_effect():
    assert r.assess(rows_for(0.01, 0.0))["primary"]["decision"] == "not_confirmed"
