"""Synthetic tests of the increment-122 band markers (no real data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg122_band_markers as r  # noqa: E402

BANDS = ("delta", "theta", "alpha", "beta")


def rows(n, shifts, kind):
    rng = np.random.default_rng(2)
    return [{"sub": p, "kind": kind, "cells": [{"region": g, "side": s, "band": b, "d_log10": float(rng.normal(shifts.get(b, 0.0), 0.03))}
                                               for g in r.REG for s in "LR" for b in BANDS]} for p in range(1, n + 1)]


def test_directions_and_usability():
    cog, d148 = rows(20, {}, "N_EC"), rows(30, {}, "N_EC")
    sed = rows(15, {"alpha": -0.5, "theta": 0.5}, "SED")
    res = r.assess(cog, d148, sed, [])
    assert res["markers"]["alpha|down"]["usable"] and res["markers"]["theta|up"]["usable"]
    assert not res["markers"]["beta|up"]["usable"] and "alpha|up" not in res["usable"]
    assert set(res["usable"]) == {"alpha|down", "theta|up"}


def test_coverage_failure_blocks_marker():
    cog = rows(20, {"alpha": -0.3}, "N_EC")
    res = r.assess(cog, rows(30, {}, "N_EC"), rows(15, {"alpha": -0.5}, "SED"), [])
    assert not res["markers"]["alpha|down"]["usable"]


def test_few_participants_not_evaluable():
    res = r.assess(rows(20, {}, "N_EC"), rows(30, {}, "N_EC"), rows(5, {"alpha": -0.5}, "SED"), [])
    assert res["markers"]["alpha|down"]["S"]["evaluable"] is False and res["usable"] == []
