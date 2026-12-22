"""Pre-registered analysis of increment 149 annotations (docs/preregistration_increment149.md).

Usage: python scripts/score_annotation149.py ANSWERS.json [ANSWERS2.json ...] [--key docs/annotation149_key.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
THR, MIN_AGREE, MIN_SENS, MIN_SPEC = 5.0, 0.8, 0.8, 0.8


def _metrics(rows):
    """rows: (weight, truth, pred) -> sensitivity, specificity, ppv."""
    w, t, p = (np.array(v, float) for v in zip(*rows))
    def div(a, b):
        return float(a / b) if b > 0 else None
    return (div((w * t * p).sum(), (w * t).sum()), div((w * (1 - t) * (1 - p)).sum(), (w * (1 - t)).sum()),
            div((w * t * p).sum(), (w * p).sum()))


def score(answers: dict, key: dict, n_boot: int = 2000) -> dict:
    items = {it["id"]: it for it in key["items"]}
    ans = {k: v for k, v in answers["answers"].items() if k in items}
    base = [it for it in key["items"] if "repeat_of" not in it]
    reps = [(it["id"], it["repeat_of"]) for it in key["items"] if "repeat_of" in it]
    pairs = [ans[a] == ans[b] for a, b in reps if a in ans and b in ans]
    agree = float(np.mean(pairs)) if pairs else None
    n_in = {}
    for it in base:
        if it["id"] in ans:
            n_in[it["stratum"]] = n_in.get(it["stratum"], 0) + 1
    out = {"rater": answers.get("rater", ""), "answered": sum(it["id"] in ans for it in base), "total": len(base),
           "unsure_share": float(np.mean([ans[it["id"]] == "unsure" for it in base if it["id"] in ans])) if n_in else None,
           "repeat_agreement": agree, "reliable": agree is not None and agree >= MIN_AGREE}
    for name, pred in (("new_5uv", lambda it: it["rms"] >= THR), ("old_ratio", lambda it: it["old_rule"])):
        for variant, unsure in (("", None), ("_unsure_no", 0), ("_unsure_yes", 1)):
            rows = []
            for it in base:
                a = ans.get(it["id"])
                if a is None or (a == "unsure" and unsure is None):
                    continue
                truth = unsure if a == "unsure" else int(a == "yes")
                rows.append((key["stratum_share"][it["stratum"]] / n_in[it["stratum"]], truth, int(pred(it)), it["stratum"]))
            if not rows:
                continue
            sens, spec, ppv = _metrics([r[:3] for r in rows])
            res = {"sensitivity": sens, "specificity": spec, "ppv": ppv}
            if not variant:
                rng = np.random.default_rng(149)
                groups = [[r[:3] for r in rows if r[3] == s] for s in sorted({r[3] for r in rows})]
                boot = [_metrics([g[i] for g in groups for i in rng.integers(0, len(g), len(g))]) for _ in range(n_boot)]
                for j, k in enumerate(("sensitivity", "specificity", "ppv")):
                    v = [b[j] for b in boot if b[j] is not None]
                    res[k + "_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
            out[name + variant] = res
    m = out.get("new_5uv", {})
    if not out["reliable"]:
        out["decision"] = "unreliable annotation: no conclusion"
    elif m.get("sensitivity") is None or m.get("specificity") is None:
        out["decision"] = "not estimable"
    else:
        out["decision"] = "keep 5 uV" if m["sensitivity"] >= MIN_SENS and m["specificity"] >= MIN_SPEC else "5 uV not confirmed"
    return out


def kappa(a: dict, b: dict) -> float | None:
    ids = sorted(set(a["answers"]) & set(b["answers"]))
    if not ids:
        return None
    cats = ["yes", "no", "unsure"]
    x, y = [a["answers"][i] for i in ids], [b["answers"][i] for i in ids]
    po = np.mean([i == j for i, j in zip(x, y)])
    pe = sum(x.count(c) * y.count(c) for c in cats) / len(ids) ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else None


def main(argv):
    keyp = ROOT / "docs/annotation149_key.json"
    if "--key" in argv:
        i = argv.index("--key")
        keyp = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    key = json.loads(keyp.read_text(encoding="utf-8"))
    sheets = [json.loads(Path(p).read_text(encoding="utf-8")) for p in argv]
    for s in sheets:
        print(json.dumps(score(s, key), ensure_ascii=False, indent=1))
    for i in range(len(sheets)):
        for j in range(i + 1, len(sheets)):
            print("kappa", sheets[i].get("rater"), sheets[j].get("rater"), kappa(sheets[i], sheets[j]))


if __name__ == "__main__":
    main(sys.argv[1:])
