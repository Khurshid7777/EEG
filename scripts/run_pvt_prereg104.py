"""Increment 104 (pre-registered: docs/preregistration_increment104.md): per-trial PVT in ds004902.

    python scripts/run_pvt_prereg104.py run OUT.jsonl
    python scripts/run_pvt_prereg104.py assess OUT.jsonl OUT.json
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BASE = "https://s3.amazonaws.com/openneuro.org"
TSV = Path(__file__).resolve().parents[1] / "docs/ds004902_participants.tsv"
NA = ("n/a", "", None)


def curl(url):
    return subprocess.run(["curl", "-sSfL", "--retry", "4", "--retry-delay", "3", url], capture_output=True, text=True, check=True).stdout


def list_pvt():
    keys, marker = [], ""
    while True:
        t = curl(f"{BASE}/?prefix=ds004902/sub-&max-keys=1000" + (f"&marker={marker}" if marker else ""))
        ks = re.findall(r"<Key>([^<]*)</Key>", t); keys += ks
        if "<IsTruncated>true</IsTruncated>" in t and ks:
            marker = ks[-1]
        else:
            break
    return [k for k in keys if k.endswith("task-pvt_beh.tsv")]


def trial_metrics(rt):
    rt = np.asarray(rt, float)
    valid = rt[rt >= 100]
    lapses = int((valid >= 500).sum())
    srt = np.sort(valid)[::-1]
    return {"n_trials": int(len(rt)), "n_valid": int(len(valid)), "false_starts": int((rt < 100).sum()), "lapses_500": lapses, "lapses_355": int((valid >= 355).sum()),
            "lapse_prop": lapses / len(valid), "mean_recip": float(np.mean(1000.0 / valid)), "median_rt": float(np.median(valid)), "sd_rt": float(np.std(valid, ddof=1)),
            "slowest10_mean": float(srt[:max(1, int(round(0.1 * len(srt))))].mean())}


def boot(vals, fn=None, n=2000, seed=0, level=98.33):
    rng = np.random.default_rng(seed)
    v = list(vals); idx = np.arange(len(v))
    out = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        out.append(fn([v[i] for i in s]) if fn else float(np.mean([v[i] for i in s])))
    a = (100 - level) / 2
    return [round(float(np.percentile(out, a)), 4), round(float(np.percentile(out, 100 - a)), 4)]


if __name__ == "__main__":
    if sys.argv[1] == "run":
        out = []
        for k in list_pvt():
            m = re.search(r"(sub-\d+)/ses-(\d)", k)
            rows = list(csv.reader(curl(f"{BASE}/{k}").splitlines(), delimiter="\t"))[1:]
            rt = [float(r[1]) for r in rows if len(r) >= 2]          # second column = reaction time, read by position (header spelling varies)
            out.append({"sub": m.group(1), "ses": int(m.group(2)), **trial_metrics(rt)})
        Path(sys.argv[2]).write_text("\n".join(json.dumps(r) for r in out) + "\n")
        print(len(out), "files")
    else:
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        P = {r["participant_id"]: r for r in csv.DictReader(open(TSV), delimiter="\t")}
        by = {}
        for r in rows:
            by.setdefault(r["sub"], {})[r["ses"]] = r
        pairs = [(s, d[1], d[2]) for s, d in by.items() if 1 in d and 2 in d]          # ses-1 = NS, ses-2 = SD
        res = {"n_files": len(rows), "n_pairs": len(pairs), "n_pairs_in_EC_main_sample_103": None}
        na = lambda v: v in NA  # noqa: E731
        ec = {s for s, r in P.items() if not na(r["EEG_SamplingTime_Closed_NS"]) and not na(r["EEG_SamplingTime_Closed_SD"])}
        res["n_pairs_in_EC_main_sample_103"] = sum(1 for p in pairs if p[0] in ec)
        for name, key, thr, sign in (("H1_lapse_prop", "lapse_prop", 0.03, +1), ("H2_mean_recip_rt", "mean_recip", -0.15, -1), ("H3_median_rt_ms", "median_rt", 10.0, +1)):
            d = [p[2][key] - p[1][key] for p in pairs]
            ci = boot(d, level=98.33)
            ok = (np.mean(d) >= thr and ci[0] > 0) if sign > 0 else (np.mean(d) <= thr and ci[1] < 0)
            res[name] = {"mean_SD_minus_NS": round(float(np.mean(d)), 4), "ci9833": ci, "confirmed": bool(ok),
                         "mean_NS": round(float(np.mean([p[1][key] for p in pairs])), 4), "mean_SD": round(float(np.mean([p[2][key] for p in pairs])), 4)}
        res["gate_behaviour_passed"] = bool(res["H1_lapse_prop"]["confirmed"] or res["H2_mean_recip_rt"]["confirmed"])
        # H4: recomputed lapse counts vs the summary table item1
        a, b, b355 = [], [], []
        for s, d in by.items():
            for ses, col in ((1, "PVT_item1_NS"), (2, "PVT_item1_SD")):
                if ses in d and s in P and not na(P[s][col]):
                    a.append(float(P[s][col])); b.append(d[ses]["lapses_500"]); b355.append(d[ses]["lapses_355"])
        res["H4"] = {"n": len(a), "rho_500": round(float(spearmanr(a, b)[0]), 3), "rho_355": round(float(spearmanr(a, b355)[0]), 3)}
        res["H4"]["confirmed"] = bool(res["H4"]["rho_500"] >= 0.70)
        # descriptive
        res["descriptive"] = {"false_start_prop_NS": round(float(np.mean([p[1]["false_starts"] / p[1]["n_trials"] for p in pairs])), 4),
                              "false_start_prop_SD": round(float(np.mean([p[2]["false_starts"] / p[2]["n_trials"] for p in pairs])), 4),
                              "slowest10_mean_NS": round(float(np.mean([p[1]["slowest10_mean"] for p in pairs])), 1), "slowest10_mean_SD": round(float(np.mean([p[2]["slowest10_mean"] for p in pairs])), 1),
                              "n_trials_mean_NS": round(float(np.mean([p[1]["n_trials"] for p in pairs])), 1), "n_trials_mean_SD": round(float(np.mean([p[2]["n_trials"] for p in pairs])), 1)}
        for name, col, key in (("rho_median_rt_vs_item2", "PVT_item2", "median_rt"), ("rho_sd_rt_vs_item3", "PVT_item3", "sd_rt")):
            x, y = [], []
            for s, d in by.items():
                for ses, suf in ((1, "NS"), (2, "SD")):
                    if ses in d and s in P and not na(P[s][f"{col}_{suf}"]):
                        x.append(float(P[s][f"{col}_{suf}"])); y.append(d[ses][key])
            res["descriptive"][name] = {"n": len(x), "rho": round(float(spearmanr(x, y)[0]), 3)}
        ordr = {}
        for p in pairs:
            ordr.setdefault(P[p[0]]["SessionOrder"], []).append(p[2]["lapse_prop"] - p[1]["lapse_prop"])
        res["descriptive"]["lapse_prop_diff_by_order"] = {k: {"n": len(v), "mean": round(float(np.mean(v)), 4)} for k, v in ordr.items()}
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
