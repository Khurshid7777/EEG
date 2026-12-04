"""Synthetic tests of the increment-118 assessment (no real data, no downloads)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg118_sedation as r  # noqa: E402

REG = ["frontal", "central", "temporal", "parietal", "occipital"]
BANDS = ["delta", "theta", "alpha", "beta", "sigma"]


def rows(n, shift, kind="SED"):
    rng = np.random.default_rng(1)
    out = []
    for p in range(1, n + 1):
        for run in (1, 2):
            cells = [{"region": g, "side": s, "band": b, "d_log10": float(rng.normal(0, 0.1) + (shift if (g in ("parietal", "occipital") and b == "alpha") else 0.0))}
                     for g in REG for s in "LR" for b in BANDS]
            out.append({"sub": p, "kind": kind, "j": run, "cells": cells})
    return out


def test_strong_effect_passes_and_null_fails():
    strong = r.assess(rows(15, -1.5) + rows(15, -1.5, "SEDR"))
    assert strong["S1"]["ok"] and strong["conclusion"] == "snr_limit_supported" and strong["S2_confirms"]
    null = r.assess(rows(15, 0.0))
    assert not null["S1"]["ok"] and null["conclusion"] == "strong_state_not_flagged"


def test_too_few_participants_not_evaluable():
    assert r.assess(rows(5, -1.5))["conclusion"] == "not_evaluable"
