"""Synthetic tests of the increment-124 marker (no real data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import run_prereg124_asymmetry_between as r  # noqa: E402
from test_prereg123_asymmetry import rows  # noqa: E402


def test_fit_uses_odd_s60_only():
    rr = [{**x, "variant": "s60"} for x in rows(40, "N_EC", sd=0.2)] + [{**x, "variant": "full"} for x in rows(40, "N_EC", sd=0.01)]
    thr, n = r.fit(rr)
    assert n == 20 and thr > 0.3         # the low-noise 'full' rows and the even participants are ignored


def test_assess_usable_with_between_session_threshold():
    an = [{"sub": i, "pairs": [{**x, "kind": "W_N3"} for x in rows(1, "W_N3", diffuse=1.0)]} for i in range(1, 16)]
    res = r.assess(rows(20, "N_EC"), rows(30, "N_EC"), rows(15, "SED", diffuse=0.8), an, thr=0.561)
    assert res["usable"] and res["C2"]["n_participants"] == 15
    lat = r.assess(rows(20, "N_EC", shift_l=1.2), rows(30, "N_EC"), rows(15, "SED"), an, thr=0.561)
    assert not lat["C1"]["ok"] and not lat["usable"]
