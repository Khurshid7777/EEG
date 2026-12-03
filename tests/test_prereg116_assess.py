"""Synthetic tests of the increment-116 assessment (no real data)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg116_local_calibration as r  # noqa: E402
from test_prereg114_assess import gen  # noqa: E402


def test_t_threshold_exceeds_normal_for_small_nu_and_converges():
    assert r.zstar(20) > r.zstar(2000) > 2.4 and abs(r.zstar(10 ** 6) - r.ZINF) < 1e-3


def test_local_calibration_covers_and_detects_clean_effect():
    cog = gen(40, 5, shift=-0.5, variant="s60")
    d148 = gen(60, 6, shift=-0.5, variant="s60")
    res = r.assess(cog, d148)
    assert res["K1"]["evaluable"] and res["K1"]["mean"] > 0.85
    assert res["K2"]["mean"] > 0.75
    assert res["decision"] in {"procedure_with_flag", "procedure_value_only"}
    assert res["ds004148"]["n_cal_10"]["integrity"] == 0


def test_sd_local_requires_all_cells():
    assert r.sd_local({1: {1: {}, 2: {}, 3: {}}, 2: {1: {}, 2: {}, 3: {}}}, [1, 2]) is None
