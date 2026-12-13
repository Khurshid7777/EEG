"""Synthetic tests of the anterior-posterior (inc 128) and focality (inc 129) metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg128_129_patterns as r  # noqa: E402


def cells(fn):
    return [{"region": g, "side": s, "band": b, "d_log10": fn(g, s, b)} for g in r.REG for s in "LR" for b in r.BANDS]


def test_ap():
    c = cells(lambda g, s, b: 0.6 if (b == "delta" and g == "frontal") else 0.1 if b == "delta" else 0.0)
    assert abs(r.ap(c) - 0.5) < 1e-9 and abs(r.ap_signed(c) - 0.5) < 1e-9
    assert r.ap(cells(lambda g, s, b: 0.7)) == 0.0                      # diffuse shift: no gradient
    assert r.ap(c[:-1]) is None or r.ap(c[:-1]) >= 0


def test_foc():
    assert r.foc(cells(lambda g, s, b: 0.7)) == 0.0                     # diffuse: not focal
    c = cells(lambda g, s, b: 0.9 if (g == "temporal" and b == "theta") else 0.0)
    assert r.foc(c) > 0.5 and r.foc(c[:-1]) is None


def test_assess_both():
    flat = cells(lambda g, s, b: 0.0)
    rows = [{"sub": f"sub-{i:02d}", "kind": "N_EC", "cells": flat} for i in range(1, 31)]
    d148 = [dict(x, variant="s60") for x in rows]
    diffuse = cells(lambda g, s, b: 0.8)
    sed = [{"sub": f"sub-{i:02d}", "kind": "SED", "cells": diffuse} for i in range(1, 16)]
    frontal = cells(lambda g, s, b: 0.9 if (g == "frontal" and b == "delta") else 0.1)
    anphy = [{"sub": i, "pairs": [{"kind": "W_N3", "cells": frontal}]} for i in range(1, 16)]
    assert r.assess("AP", rows, d148, sed, anphy)["usable"]
    anphy_d = [{"sub": i, "pairs": [{"kind": "W_N3", "cells": diffuse}]} for i in range(1, 16)]
    assert r.assess("FOC", rows, d148, sed, anphy_d)["usable"]
    assert not r.assess("FOC", rows, d148, sed, anphy)["usable"]
