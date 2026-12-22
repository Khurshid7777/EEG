"""Increment 149: the pre-registered scoring rules."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_annotation149 import kappa, score  # noqa: E402


def _key():
    items = [{"id": f"w{i}", "stratum": i % 2, "rms": 9.0 if i % 2 else 2.0, "old_rule": False} for i in range(40)]
    items += [{"id": f"r{i}", "stratum": i % 2, "rms": 0.0, "old_rule": False, "repeat_of": f"w{i}"} for i in range(10)]
    return {"items": items, "stratum_share": [0.5, 0.5]}


def _sheet(flip=()):
    ans = {f"w{i}": ("yes" if (i % 2) != (i in flip) else "no") for i in range(40)}
    ans.update({f"r{i}": ans[f"w{i}"] for i in range(10)})
    return {"rater": "x", "answers": ans}


def test_perfect_rule_is_kept_and_old_rule_scores_zero_sensitivity():
    r = score(_sheet(), _key(), n_boot=50)
    assert r["new_5uv"]["sensitivity"] == 1.0 and r["new_5uv"]["specificity"] == 1.0 and r["decision"] == "keep 5 uV"
    assert r["old_ratio"]["sensitivity"] == 0.0 and r["repeat_agreement"] == 1.0


def test_disagreement_and_unreliable_repeats():
    r = score(_sheet(flip=set(range(0, 40, 4))), _key(), n_boot=50)
    assert r["decision"] == "5 uV not confirmed"
    bad = _sheet()
    for i in range(10):
        bad["answers"][f"r{i}"] = "unsure"
    assert score(bad, _key(), n_boot=50)["decision"].startswith("unreliable")
    assert kappa(_sheet(), _sheet()) == 1.0
