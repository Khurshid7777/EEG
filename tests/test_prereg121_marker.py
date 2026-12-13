"""Synthetic tests of the increment-121 marker (no real data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg121_delta_marker as r  # noqa: E402


def rows(n, shift, kind, sd=0.1):
    rng = np.random.default_rng(1)
    return [{"sub": p, "kind": kind, "cells": [{"region": k[0], "side": k[1], "band": k[2], "d_log10": float(rng.normal(shift, sd))} for k in r.DELTA]}
            for p in range(1, n + 1)]


def test_marker_rates_and_decision():
    res = r.assess(rows(20, 0.0, "N_EC"), rows(30, 0.0, "N_EC"), rows(15, 0.9, "SED"), [])
    assert res["B1"]["ok"] and res["B2"]["ok"] and res["B3"]["ok"] and res["decision"] == "marker_allowed_after_clinical_review"
    bad = r.assess(rows(20, 0.5, "N_EC"), rows(30, 0.0, "N_EC"), rows(15, 0.9, "SED"), [])
    assert not bad["B1"]["ok"] and bad["decision"] == "not_introduced"
    few = r.assess(rows(20, 0.0, "N_EC"), rows(30, 0.0, "N_EC"), rows(5, 0.9, "SED"), [])
    assert few["B3"]["evaluable"] is False and few["decision"] == "not_introduced"


def test_fit_is_95th_percentile():
    an = [{"sub": i, "pairs": [{"kind": "N2_N2", "cells": [{"region": k[0], "side": k[1], "band": k[2], "d_log10": i / 100} for k in r.DELTA]}]} for i in range(1, 101)]
    assert abs(r.fit(an) - 0.9505) < 2e-3 or abs(r.fit(an) - 0.95) < 0.01
