"""Synthetic tests of the increment-123 asymmetry marker (no real data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg123_asymmetry as r  # noqa: E402


def rows(n, kind, shift_l=0.0, diffuse=0.0, sd=0.03):
    rng = np.random.default_rng(4)
    out = []
    for p in range(1, n + 1):
        cells = [{"region": g, "side": s, "band": b, "d_log10": float(rng.normal(diffuse + (shift_l if (s == "L" and g == "temporal") else 0.0), sd))}
                 for g in r.REG for s in "LR" for b in r.BANDS]
        out.append({"sub": p, "kind": kind, "cells": cells})
    return out


def test_asym_statistic_and_diffuse_vs_lateral():
    a = r.asym(rows(1, "x", shift_l=0.6)[0]["cells"])
    assert a is not None and 0.5 < a < 0.75
    assert r.asym(rows(1, "x", diffuse=0.9)[0]["cells"]) < 0.2      # a diffuse shift is not lateralised
    assert r.asym(rows(1, "x")[0]["cells"][:5]) is None


def test_assess_usable_and_failures():
    an = [{"sub": i, "pairs": [{**x, "kind": "W_N3"} for x in rows(1, "W_N3", diffuse=1.0) if True]} for i in range(1, 16)]
    res = r.assess(rows(20, "N_EC"), rows(30, "N_EC"), rows(15, "SED", diffuse=0.8), an)
    assert res["usable"] and res["C1"]["ok"] and res["Sp1"]["ok"] and res["Sp2"]["ok"]
    bad = r.assess(rows(20, "N_EC", shift_l=0.6), rows(30, "N_EC"), rows(15, "SED", diffuse=0.8), an)
    assert not bad["C1"]["ok"] and not bad["usable"]
    few = r.assess(rows(20, "N_EC"), rows(30, "N_EC"), rows(5, "SED"), an)
    assert few["Sp1"]["evaluable"] is False and not few["usable"]
