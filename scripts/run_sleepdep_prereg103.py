"""Increment 103 (pre-registered: docs/preregistration_increment103.md): common alpha dynamics under sleep deprivation, OpenNeuro ds004902.

    PYTHONPATH=src python scripts/run_sleepdep_prereg103.py run OUT.jsonl [--cond eyesclosed|eyesopen] [--workers 3]
    PYTHONPATH=src python scripts/run_sleepdep_prereg103.py assess OUT.jsonl OUT.json
"""
import csv
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BASE = "https://s3.amazonaws.com/openneuro.org/ds004902"
LOBES = ["frontal", "central", "temporal", "parietal", "occipital"]
MIN_CLEAN = 30
TSV = Path(__file__).resolve().parents[1] / "docs/ds004902_participants.tsv"
NA = ("n/a", "", None)


def participants():
    return list(csv.DictReader(open(TSV), delimiter="\t"))


def pc(X):
    ev, vec = np.linalg.eigh(np.cov(X))
    v = vec[:, -1] * (1.0 if vec[:, -1].sum() >= 0 else -1.0)
    return float(ev[-1]), float(ev.sum()), v @ (X - X.mean(axis=1, keepdims=True))


def metrics(sig):
    from neurolens.layer3_features.regional import REGIONS, regional_series
    ser = regional_series(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, win_s=4.0)
    names = ser["channels"]
    L = {b: np.asarray(ser["log10_abs"][b], float) for b in ("delta", "theta", "alpha", "beta")}
    nonalpha = np.log10(10 ** L["delta"] + 10 ** L["theta"] + 10 ** L["beta"])
    A = L["alpha"].copy()
    for ch, w in ser.get("bad_windows_by_channel", {}).items():
        if ch in names and w:
            A[names.index(ch), list(w)] = np.nan
            nonalpha[names.index(ch), list(w)] = np.nan
    ok = np.array([not a for a in ser["artefact"]])
    Xa, Xn = [], []
    for lobe in LOBES:
        for odd in (1, 0):
            idx = [names.index(c) for c in REGIONS[lobe] if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
            if idx:
                Xa.append(np.nanmean(A[idx], axis=0)); Xn.append(np.nanmean(nonalpha[idx], axis=0))
    Xa, Xn = np.array(Xa), np.array(Xn)
    keep = ok & np.isfinite(Xa).all(axis=0) & np.isfinite(Xn).all(axis=0)
    if keep.sum() < MIN_CLEAN:
        return {"eligible": False, "why": f"clean_windows<{MIN_CLEAN}:{int(keep.sum())}"}
    Xa, Xn = Xa[:, keep], Xn[:, keep]
    N = Xn.mean(axis=0)
    R = np.array([Xa[i] - np.polyval(np.polyfit(N, Xa[i], 1), N) for i in range(Xa.shape[0])])
    l1, tot, score = pc(Xa)
    l1r, _, _ = pc(R)
    return {"eligible": True, "n_clean": int(keep.sum()), "G_a": float(Xa.mean()), "pc1_share": l1 / tot, "A_common": float(np.sqrt(l1)),
            "N": float(N.mean()), "A_common_res": float(np.sqrt(l1r)), "ac1": float(np.corrcoef(score[:-1], score[1:])[0, 1])}


def one(item):
    sub, ses, cond = item
    from neurolens.layer1_ingest.registry import ingest
    try:
        stem = f"{sub}_ses-{ses}_task-{cond}_eeg"
        with tempfile.TemporaryDirectory() as d:
            for ext in ("set", "fdt"):
                subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "4", "-o", str(Path(d) / f"{stem}.{ext}"),
                                f"{BASE}/{sub}/ses-{ses}/eeg/{stem}.{ext}"], check=True)
            sig = ingest(Path(d) / f"{stem}.set")
        return {"sub": sub, "ses": ses, "cond": cond, **metrics(sig)}
    except Exception as exc:  # noqa: BLE001
        return {"sub": sub, "ses": ses, "cond": cond, "eligible": False, "why": "error:" + repr(exc)[:120]}


def boot_stat(pairs, fn, n=2000, seed=0, level=95):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        try:
            vals.append(fn([pairs[i] for i in s]))
        except Exception:  # noqa: BLE001
            pass
    lo, hi = {95: (2.5, 97.5), 9875: (0.625, 99.375)}[level]
    return [round(float(np.percentile(vals, lo)), 3), round(float(np.percentile(vals, hi)), 3)]


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cond = sys.argv[sys.argv.index("--cond") + 1] if "--cond" in sys.argv else "eyesclosed"
        col = "Closed" if cond == "eyesclosed" else "Open"
        rows = [r for r in participants() if r[f"EEG_SamplingTime_{col}_NS"] not in NA and r[f"EEG_SamplingTime_{col}_SD"] not in NA]
        items = [(r["participant_id"], ses, cond) for r in rows for ses in (1, 2)]
        out = Path(sys.argv[2]); done = set()
        if out.exists():
            done = {(json.loads(l)["sub"], json.loads(l)["ses"], json.loads(l)["cond"]) for l in out.read_text().splitlines()}
        todo = [i for i in items if i not in done]
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(w) as ex, open(out, "a") as fh:
            for r in ex.map(one, todo):
                fh.write(json.dumps(r) + "\n"); fh.flush()
    else:
        P = {r["participant_id"]: r for r in participants()}
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        by = {}
        for r in rows:
            by.setdefault(r["sub"], {})[r["ses"]] = r
        pairs = []                    # (sub, NS record, SD record): ses-1 = NS, ses-2 = SD (README)
        for s, d in by.items():
            if d.get(1, {}).get("eligible") and d.get(2, {}).get("eligible"):
                pairs.append((s, d[1], d[2]))
        diff = lambda k: [p[2][k] - p[1][k] for p in pairs]  # noqa: E731
        num = lambda s, c: float(P[s][c]) if P[s][c] not in NA else np.nan  # noqa: E731
        res = {"n_participants_listed": len(by), "n_pairs_eligible": len(pairs),
               "excluded": [{"sub": s, "why": [d[k].get("why") for k in d if not d[k].get("eligible")]} for s, d in by.items() if not (d.get(1, {}).get("eligible") and d.get(2, {}).get("eligible"))]}
        def paired_beh(col):
            v = [(num(s, f"{col}_SD") - num(s, f"{col}_NS")) for s, _, _ in pairs]
            v = [x for x in v if np.isfinite(x)]
            return v
        for name, col, thr in (("H0_pvt_lapses", "PVT_item1", 2.0), ("H0_sss", "SSS", 0.5)):
            v = paired_beh(col)
            ci = boot_stat([(x,) for x in v], lambda b: float(np.mean([t[0] for t in b])))
            res[name] = {"n": len(v), "mean_SD_minus_NS": round(float(np.mean(v)), 3), "ci95": ci, "confirmed": bool(np.mean(v) >= thr and ci[0] > 0)}
        res["H0"] = bool(res["H0_pvt_lapses"]["confirmed"] and res["H0_sss"]["confirmed"])
        mk = lambda k: boot_stat(pairs, lambda b, k=k: float(np.mean([p[2][k] - p[1][k] for p in b])))  # noqa: E731
        d = diff("G_a"); ci = mk("G_a")
        res["H1_G_a"] = {"mean_SD_minus_NS": round(float(np.mean(d)), 3), "ci95": ci, "criterion_met": bool(abs(np.mean(d)) >= 0.05 and (ci[0] > 0 or ci[1] < 0))}
        for name, k, thr in (("H2_A_common", "A_common", 0.03), ("H3_A_common_res", "A_common_res", 0.02)):
            d = diff(k); ci = boot_stat(pairs, lambda b, k=k: float(np.mean([p[2][k] - p[1][k] for p in b])), level=9875)
            res[name] = {"mean_SD_minus_NS": round(float(np.mean(d)), 4), "ci9875": ci, "confirmed": bool(np.mean(d) >= thr and ci[0] > 0)}
        res["descriptive"] = {"pc1_share_mean_NS": round(float(np.mean([p[1]["pc1_share"] for p in pairs])), 3), "pc1_share_mean_SD": round(float(np.mean([p[2]["pc1_share"] for p in pairs])), 3),
                              "A_common_mean_NS": round(float(np.mean([p[1]["A_common"] for p in pairs])), 4), "A_common_mean_SD": round(float(np.mean([p[2]["A_common"] for p in pairs])), 4),
                              "ac1_mean_NS": round(float(np.mean([p[1]["ac1"] for p in pairs])), 3), "ac1_mean_SD": round(float(np.mean([p[2]["ac1"] for p in pairs])), 3)}
        h4 = [(p[2]["A_common"] - p[1]["A_common"], num(p[0], "PVT_item1_SD") - num(p[0], "PVT_item1_NS")) for p in pairs]
        h4 = [t for t in h4 if np.isfinite(t[1])]
        rho = float(spearmanr([t[0] for t in h4], [t[1] for t in h4])[0])
        ci = boot_stat(h4, lambda b: float(spearmanr([t[0] for t in b], [t[1] for t in b])[0]), level=9875)
        res["H4_rho_dA_dLapses"] = {"n": len(h4), "rho": round(rho, 3), "ci9875": ci, "confirmed": bool(rho >= 0.30 and ci[0] > 0)}
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
