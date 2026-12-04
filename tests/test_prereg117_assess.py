import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg117_effect_size as r  # noqa: E402
from test_prereg114_assess import gen  # noqa: E402


def test_weaker_effect_is_detected():
    strong, weak = gen(60, 1, shift=-0.5, variant="s60"), gen(30, 2, shift=-0.15, variant="s60")
    res = r.assess(weak, strong, gen(20, 3, shift=-0.5, variant="full"))
    assert res["R3_E_standardized"]["ci95"][1] < 0.75 and res["conclusion"] == "effect_weaker_in_COG"
    same = r.assess(gen(40, 4, shift=-0.4, variant="s60"), gen(60, 5, shift=-0.4, variant="s60"), gen(20, 3, variant="full"))
    assert same["conclusion"] in {"effect_comparable", "not_distinguishable"}
