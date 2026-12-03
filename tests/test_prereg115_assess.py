"""Synthetic tests of the increment-115 assessment (no real data)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg115_posterior_max as r  # noqa: E402
from test_prereg114_assess import gen  # noqa: E402


def test_zstar_is_sidak_k4():
    assert abs(r.ZSTAR - 2.491) < 2e-3 and r.K == 4


def test_clean_effect_is_flagged_and_null_is_not():
    ds = gen(60, 1, shift=-0.5) + gen(60, 1, shift=-0.5, variant="full")
    cog = gen(29, 2, shift=-0.5)
    d902 = gen(40, 3, shift=-0.5, variant="full")
    res = r.assess(cog, ds, d902)
    assert res["integrity"]["ds004148_s60"] == 0
    assert res["Z1"]["ok"] and res["Z2"]["ok"] and res["decision_60s"] == "flag_with_caveat"
    null = r.assess(gen(29, 2), gen(60, 1) + gen(60, 1, variant="full"), gen(40, 3, variant="full"))
    assert null["Z2"]["mean"] < 0.3


def test_missing_cell_pair_is_skipped():
    sd = {k: 0.1 for k in r.CELLS}
    assert r.zvec([{"region": "occipital", "side": "L", "band": "alpha", "d_log10": 0.1}], sd) is None
