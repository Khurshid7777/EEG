"""Synthetic tests of posterior alpha reactivity (increment 130)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg130_alpha_reactivity as r  # noqa: E402


def cells(a_post, a_other=0.0):
    return [{"region": g, "side": s, "band": "alpha", "d_log10": a_post if g in ("occipital", "parietal") else a_other} for g in ("frontal", "central", "temporal", "parietal", "occipital") for s in "LR"]


def test_drop():
    assert abs(r.drop(cells(-0.6)) - 0.6) < 1e-9
    assert abs(r.drop(cells(0.0, -0.9))) < 1e-9          # frontal/central alpha is not used
    assert r.drop([c for c in cells(-0.6) if c["region"] != "occipital"]) is None


def test_assess():
    null = [{"sub": f"sub-{i:02d}", "kind": "N_EC", "cells": cells(0.0)} for i in range(1, 31)]
    con = [{"sub": f"sub-{i:02d}", "kind": "C", "cells": cells(-0.8)} for i in range(1, 31)]
    d148 = [dict(x, variant="s60") for x in null + con]
    assert r.assess(null + con, d148)["usable"]
    assert not r.assess(null + [dict(x, cells=cells(0.0)) for x in con], d148)["usable"]
