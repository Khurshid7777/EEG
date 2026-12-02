"""Increment 106 (pre-registered: docs/preregistration_increment106.md): PVT reconstructed from COG-BCI EEG markers.

    PYTHONPATH=src:scripts python scripts/run_pvt_markers_prereg106.py run OUT.jsonl
    PYTHONPATH=src:scripts python scripts/run_pvt_markers_prereg106.py assess OUT.jsonl OUT.json
"""
import io
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
FS = 500.0


def member(zf, ses, folder, fname):
    pat = re.compile(rf"(^|/)ses-S{ses}/{folder}/{re.escape(fname)}$", re.I)
    hits = [n for n in zf.namelist() if pat.search(n)]
    if len(hits) != 1:
        raise KeyError(f"S{ses} {folder}/{fname}: {len(hits)}")
    return hits[0]


def one(sub):
    from cogbci_zip import open_subject
    out = []
    try:
        zf = open_subject(sub)
        for ses in (1, 2, 3):
            r = {"sub": sub, "ses": ses}
            try:
                m = sio.loadmat(io.BytesIO(zf.read(member(zf, ses, "eeg", "PVT.set"))), squeeze_me=True, struct_as_record=False)
                ev = np.atleast_1d(m["event"])
                seq = [(str(e.type), float(e.latency)) for e in ev if str(e.type) in ("11", "13", "14")]
                trials, i = [], 0
                while i + 2 < len(seq):                                    # strict 11 -> 13 -> 14 triplets
                    if seq[i][0] == "11" and seq[i + 1][0] == "13" and seq[i + 2][0] == "14":
                        nxt = seq[i + 3][1] if i + 3 < len(seq) and seq[i + 3][0] == "11" else None
                        trials.append({"isi": (seq[i + 1][1] - seq[i][1]) / FS, "rt": (seq[i + 2][1] - seq[i + 1][1]) / FS * 1000.0,
                                       "fb": ((nxt - seq[i + 2][1]) / FS) if nxt is not None else None})
                        i += 3
                    else:
                        i += 1
                r["n_events_11_13_14"] = len(seq)
                r["trials"] = trials
                if sub == 1 and ses == 1:
                    mm = sio.loadmat(io.BytesIO(zf.read(member(zf, ses, "behavioral", "PVT.mat"))), squeeze_me=True, struct_as_record=False)["PVT"]
                    r["mat_rt_ms"] = (np.asarray(mm.reaction_times, float) * 1000.0).tolist()
            except Exception as exc:  # noqa: BLE001
                r["error"] = repr(exc)[:150]
            out.append(r)
    except Exception as exc:  # noqa: BLE001
        out.append({"sub": sub, "ses": 0, "error": repr(exc)[:150]})
    return out


def clusterboot(items, fn, n=2000, seed=0, level=98.33):
    rng = np.random.default_rng(seed)
    subs = sorted({t["sub"] for t in items}); by = {s: [t for t in items if t["sub"] == s] for s in subs}
    vals = []
    for _ in range(n):
        pick = rng.choice(subs, len(subs))
        try:
            vals.append(fn([t for s in pick for t in by[s]]))
        except Exception:  # noqa: BLE001
            pass
    a = (100 - level) / 2
    return [round(float(np.nanpercentile(vals, a)), 3), round(float(np.nanpercentile(vals, 100 - a)), 3)]


if __name__ == "__main__":
    if sys.argv[1] == "run":
        with ThreadPoolExecutor(3) as ex, open(sys.argv[2], "w") as fh:
            for res in ex.map(one, range(1, 30)):
                for r in res:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
    else:
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        sess = [r for r in rows if r.get("ses") and "trials" in r]
        res = {"n_sessions": len(sess), "n_errors": sum(1 for r in rows if "error" in r)}
        # ---- validity gates
        v1 = [len(r["trials"]) == 90 for r in sess]
        isi_in = [np.mean([2.0 <= t["isi"] <= 10.0 for t in r["trials"]]) if r["trials"] else 0.0 for r in sess]
        fb_med = [np.median([t["fb"] for t in r["trials"] if t["fb"] is not None]) if any(t["fb"] is not None for t in r["trials"]) else np.nan for r in sess]
        rt_ok = [np.mean([100 <= t["rt"] <= 3000 for t in r["trials"]]) if r["trials"] else 0.0 for r in sess]
        res["V1_share_sessions_90_triplets"] = round(float(np.mean(v1)), 3)
        res["V2_median_share_isi_2_10"] = round(float(np.median(isi_in)), 3)
        res["V3_share_sessions_fb_median_0.45_0.60"] = round(float(np.mean([0.45 <= x <= 0.60 for x in fb_med if np.isfinite(x)])), 3)
        res["V4_median_share_rt_100_3000"] = round(float(np.median(rt_ok)), 3)
        r11 = next((r for r in sess if r["sub"] == 1 and r["ses"] == 1), None)
        if r11 and "mat_rt_ms" in r11 and len(r11["trials"]) == len(r11["mat_rt_ms"]):
            res["V5_pearson_sub01_S1_vs_mat"] = round(float(pearsonr([t["rt"] for t in r11["trials"]], r11["mat_rt_ms"])[0]), 4)
        else:
            res["V5_pearson_sub01_S1_vs_mat"] = None
        gates = res["V1_share_sessions_90_triplets"] >= 0.90 and res["V2_median_share_isi_2_10"] >= 0.95 and res["V3_share_sessions_fb_median_0.45_0.60"] >= 0.90 and res["V4_median_share_rt_100_3000"] >= 0.95
        res["gates_V1_V4_passed"] = bool(gates)
        # ---- per-session PVT metrics
        for r in sess:
            v = np.array([t["rt"] for t in r["trials"] if t["rt"] >= 100.0], float)
            r["m"] = {"lapse_prop": float((v >= 500).mean()) if len(v) else np.nan, "median_rt": float(np.median(v)) if len(v) else np.nan, "mean_recip": float(np.mean(1000.0 / v)) if len(v) else np.nan, "n_valid": int(len(v))}
        res["pvt_summary"] = {"mean_lapse_prop": round(float(np.nanmean([r["m"]["lapse_prop"] for r in sess])), 4), "mean_median_rt": round(float(np.nanmean([r["m"]["median_rt"] for r in sess])), 1),
                              "distinct_median_rt_values": int(len({round(r["m"]["median_rt"], 2) for r in sess}))}
        if gates:
            A = {}
            for l in open("docs/increment105_cogbci.jsonl"):
                x = json.loads(l)
                if x.get("ses") and x["beg"].get("eligible"):
                    A[(x["sub"], x["ses"])] = x["beg"]["A_glob"]
            kss = {}
            import csv
            for q in csv.DictReader(open("docs/cogbci_KSS.txt")):
                kss[(int(q["sbj"]), int(q["sess"]), int(q["condition"]))] = float(q["score"])
            base = [dict(sub=r["sub"], ses=r["ses"], a=A[(r["sub"], r["ses"])], **r["m"]) for r in sess if (r["sub"], r["ses"]) in A and np.isfinite(r["m"]["median_rt"])]

            def centred(rows_, key):
                by, out = {}, []
                for t in rows_:
                    by.setdefault(t["sub"], []).append(t)
                for s, L in by.items():
                    if len(L) < 2:
                        continue
                    a = np.array([t["a"] for t in L]); b = np.array([t[key] for t in L])
                    out += [{"sub": s, "x": x, "y": y} for x, y in zip(a - a.mean(), b - b.mean())]
                return out

            def rho_key(rows_, key):
                c = centred(rows_, key)
                return float(spearmanr([t["x"] for t in c], [t["y"] for t in c])[0])
            conf = {}
            for name, key, thr, sgn in (("H3_median_rt", "median_rt", -0.20, -1), ("H4_mean_recip", "mean_recip", 0.20, +1), ("H5_lapse_prop", "lapse_prop", -0.20, -1)):
                n = len(centred(base, key)); v = rho_key(base, key); ci = clusterboot(base, lambda rr, key=key: rho_key(rr, key))
                ok = (v <= thr and ci[1] < 0) if sgn < 0 else (v >= thr and ci[0] > 0)
                res[name] = {"n_sessions": n, "rho": round(v, 3), "ci9833": ci, "confirmed": bool(ok)}; conf[name] = ok
            k = sum(conf.values())
            res["decision"] = "performance_link_supported" if k >= 2 else ("exploratory_hint" if k == 1 else "no_support")
            ks = [(r, kss.get((r["sub"], r["ses"], 0))) for r in base]
            ks = [(r, v) for r, v in ks if v is not None]
            res["descriptive"] = {"rho_KSS_beginning_vs_median_rt": round(float(spearmanr([v for _, v in ks], [r["median_rt"] for r, _ in ks])[0]), 3),
                                  "rho_KSS_beginning_vs_lapse_prop": round(float(spearmanr([v for _, v in ks], [r["lapse_prop"] for r, _ in ks])[0]), 3), "n": len(ks)}
        else:
            res["decision"] = "reconstruction_invalid"
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
