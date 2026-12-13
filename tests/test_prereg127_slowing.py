"""Synthetic tests of the slowing index (increment 127)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg127_slowing as r  # noqa: E402

BANDS = ("delta", "theta", "alpha", "beta")


def cells(d):
    return [{"region": g, "side": s, "band": b, "d_log10": d[b]} for g in r.REG for s in "LR" for b in BANDS]


def test_si_values():
    assert abs(r.si(cells({"delta": 0.6, "theta": 0.4, "alpha": 0.0, "beta": 0.0})) - 0.5) < 1e-9
    assert abs(r.si(cells({"delta": 0.3, "theta": 0.3, "alpha": 0.3, "beta": 0.3}))) < 1e-9          # global scaling: no slowing
    assert abs(r.si(cells({"delta": -0.2, "theta": -0.2, "alpha": 0.2, "beta": 0.2})) + 0.4) < 1e-9   # faster
    assert r.si(cells({"delta": 0, "theta": 0, "alpha": 0, "beta": 0})[:-1]) is None


def test_rates_and_assess():
    slow, flat = cells({"delta": 0.8, "theta": 0.6, "alpha": 0, "beta": 0}), cells({"delta": 0.0, "theta": 0.0, "alpha": 0.0, "beta": 0.0})
    rows = [{"sub": f"sub-{i:02d}", "kind": "N_EC", "cells": flat} for i in range(1, 31)]
    assert all(v == 0.0 for v in r.rates(rows, "N_EC", r.THETA_S).values())
    sed = [{"sub": f"sub-{i:02d}", "kind": "SED", "cells": slow} for i in range(1, 16)]
    assert all(v == 1.0 for v in r.rates(sed, "SED", r.THETA_S).values())
    anphy = [{"sub": i, "pairs": [{"kind": "W_N3", "cells": slow}]} for i in range(1, 16)]
    res = r.assess(rows, [dict(x, variant="s60") for x in rows], sed, anphy)
    assert res["usable"] and res["S1"]["mean"] == 1.0
    bad = r.assess([dict(x, cells=slow) for x in rows], [dict(x, variant="s60") for x in rows], sed, anphy)
    assert not bad["usable"] and not bad["C1"]["ok"]
