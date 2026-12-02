"""Increment 105 (pre-registered: docs/preregistration_increment105.md + amendment): COG-BCI, common alpha vs state.

    PYTHONPATH=src:scripts python scripts/run_cogbci_prereg105.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src:scripts python scripts/run_cogbci_prereg105.py assess OUT.jsonl OUT.json
"""
import csv
import io
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
LOBES = ["frontal", "central", "temporal", "parietal", "occipital"]
N_WIN, WIN_S = 20, 2.0
KSS = Path(__file__).resolve().parents[1] / "docs/cogbci_KSS.txt"


def member(zf, sub, ses, folder, fname):
    """Resolve a zip member by name: some archives have a doubled sub-XX/sub-XX/ prefix and the case of file names varies (technical fix, attempt 2)."""
    import re
    pat = re.compile(rf"(^|/)ses-S{ses}/{folder}/{re.escape(fname)}$", re.I)
    hits = [n for n in zf.namelist() if pat.search(n)]
    if len(hits) != 1:
        raise KeyError(f"{sub} S{ses} {folder}/{fname}: {len(hits)} matches")
    return hits[0]


def rec_metrics(zf, sub, ses, name):
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer3_features.regional import REGIONS, regional_series
    from neurolens.pipeline.config_loader import load_configs
    with tempfile.TemporaryDirectory() as d:
        for ext in ("set", "fdt"):
            Path(d, f"{name}.{ext}").write_bytes(zf.read(member(zf, sub, ses, "eeg", f"{name}.{ext}")))
        sig = ingest(Path(d) / f"{name}.set")
    sig = apply_filters(sig, load_configs().filters)                       # amendment: the data are unfiltered
    ser = regional_series(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, win_s=WIN_S, min_win_s=WIN_S)
    names = ser["channels"]
    A = np.asarray(ser["log10_abs"]["alpha"], float).copy()
    for ch, bad in ser.get("bad_windows_by_channel", {}).items():
        if ch in names and bad:
            A[names.index(ch), list(bad)] = np.nan
    ok = np.array([not a for a in ser["artefact"]])
    rows = []
    for lobe in LOBES:
        for odd in (1, 0):
            idx = [names.index(c) for c in REGIONS[lobe] if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
            if idx:
                with np.errstate(all="ignore"):
                    rows.append(np.nanmean(A[idx], axis=0))
    X = np.array(rows)
    keep = np.flatnonzero(ok & np.isfinite(X).all(axis=0))
    if len(names) < 8 or len(rows) < 6 or len(keep) < N_WIN:
        return {"eligible": False, "why": f"n_std={len(names)},cells={len(rows)},clean={len(keep)}"}
    Xk = X[:, keep[:N_WIN]]
    g = Xk.mean(axis=0)
    ev = np.linalg.eigvalsh(np.cov(Xk))[::-1]
    return {"eligible": True, "n_std_channels": len(names), "A_glob": float(np.std(g, ddof=1)), "G_a": float(g.mean()), "A_pc1": float(np.sqrt(ev[0])), "pc1_share": float(ev[0] / ev.sum())}


def pvt_metrics(zf, sub, ses):
    m = sio.loadmat(io.BytesIO(zf.read(member(zf, sub, ses, "behavioral", "PVT.mat"))), squeeze_me=True, struct_as_record=False)["PVT"]
    rt = np.asarray(m.reaction_times, float) * 1000.0
    err = np.asarray(m.error_trial).astype(int)
    v = rt[(rt >= 100) & np.isfinite(rt)]
    v2 = rt[(rt >= 100) & np.isfinite(rt) & (err == 0)]
    return {"n_trials": int(len(rt)), "lapse_prop": float((v >= 500).mean()), "median_rt": float(np.median(v)), "mean_recip": float(np.mean(1000.0 / v)), "n_error_flag": int(err.sum()),
            "median_rt_noerr": float(np.median(v2)) if len(v2) else None}


def one(sub):
    from cogbci_zip import open_subject
    out = []
    try:
        zf = open_subject(sub)
        for ses in (1, 2, 3):
            r = {"sub": sub, "ses": ses}
            for tag, name in (("beg", "RS_Beg_EC"), ("end", "RS_End_Ec")):
                try:
                    r[tag] = rec_metrics(zf, sub, ses, name)
                except Exception as exc:  # noqa: BLE001
                    r[tag] = {"eligible": False, "why": "error:" + repr(exc)[:100]}
            try:
                r["pvt"] = pvt_metrics(zf, sub, ses)
            except Exception as exc:  # noqa: BLE001
                r["pvt"] = {"error": repr(exc)[:100]}
            out.append(r)
    except Exception as exc:  # noqa: BLE001
        out.append({"sub": sub, "ses": 0, "error": repr(exc)[:150]})
    return out


def clusterboot(rows, fn, n=2000, seed=0, level=98.33):
    rng = np.random.default_rng(seed)
    subs = sorted({r["sub"] for r in rows}); by = {s: [r for r in rows if r["sub"] == s] for s in subs}
    vals = []
    for _ in range(n):
        pick = rng.choice(subs, len(subs))
        try:
            vals.append(fn([r for s in pick for r in by[s]]))
        except Exception:  # noqa: BLE001
            pass
    a = (100 - level) / 2
    return [round(float(np.nanpercentile(vals, a)), 3), round(float(np.nanpercentile(vals, 100 - a)), 3)]


def rho(x, y):
    return float(spearmanr(x, y)[0])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        done = set()
        out = Path(sys.argv[2])
        if out.exists():
            done = {json.loads(l)["sub"] for l in out.read_text().splitlines()}
        todo = [s for s in range(1, 30) if s not in done]
        with ProcessPoolExecutor(w) as ex, open(out, "a") as fh:
            for res in ex.map(one, todo):
                for r in res:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
    else:
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        kss = {}
        for r in csv.DictReader(open(KSS)):
            kss[(int(r["sbj"]), int(r["sess"]), int(r["condition"]))] = float(r["score"])
        sess = [r for r in rows if r.get("ses")]
        for r in sess:
            r["kss0"], r["kss1"] = kss.get((r["sub"], r["ses"], 0)), kss.get((r["sub"], r["ses"], 1))
        res = {"n_participants": len({r["sub"] for r in sess}), "n_sessions": len(sess),
               "n_rec_eligible": {t: sum(1 for r in sess if r[t].get("eligible")) for t in ("beg", "end")},
               "ineligible_reasons": {}}
        for r in sess:
            for t in ("beg", "end"):
                if not r[t].get("eligible"):
                    k = str(r[t].get("why"))[:40]; res["ineligible_reasons"][k] = res["ineligible_reasons"].get(k, 0) + 1
        # H0
        k0 = [r for r in sess if r["kss0"] is not None and r["kss1"] is not None]
        dk = lambda rr: float(np.mean([r["kss1"] - r["kss0"] for r in rr]))  # noqa: E731
        ci = clusterboot(k0, dk, level=95)
        res["H0_kss"] = {"n_sessions": len(k0), "mean_end_minus_beg": round(dk(k0), 3), "ci95": ci, "confirmed": bool(dk(k0) >= 0.5 and ci[0] > 0)}
        # H2
        h2 = [r for r in k0 if r["beg"].get("eligible") and r["end"].get("eligible")]
        f2 = lambda rr: rho([r["end"]["A_glob"] - r["beg"]["A_glob"] for r in rr], [r["kss1"] - r["kss0"] for r in rr])  # noqa: E731
        ci = clusterboot(h2, f2); v = f2(h2)
        res["H2_dAglob_vs_dKSS"] = {"n_sessions": len(h2), "rho": round(v, 3), "ci9833": ci, "confirmed": bool(v <= -0.20 and ci[1] < 0)}
        # H3 / H4 person-centred
        def centred(rr, key):
            out = []
            by = {}
            for r in rr:
                by.setdefault(r["sub"], []).append(r)
            for s, L in by.items():
                if len(L) < 2:
                    continue
                a = np.array([r["beg"]["A_glob"] for r in L]); b = np.array([r["pvt"][key] for r in L])
                for r, x, y in zip(L, a - a.mean(), b - b.mean()):
                    out.append({"sub": s, "x": x, "y": y})
            return out
        base = [r for r in sess if r["beg"].get("eligible") and "median_rt" in r.get("pvt", {})]
        for name, key, thr, sgn in (("H3_Aglob_vs_median_rt", "median_rt", -0.20, -1), ("H4_Aglob_vs_mean_recip", "mean_recip", 0.20, +1)):
            c0 = centred(base, key); n = len(c0)
            if n == 0 or float(np.std([t["y"] for t in c0])) == 0.0:       # data defect: PVT.mat identical in every participant/session
                res[name] = {"n_sessions": n, "rho": None, "ci9833": None, "confirmed": False, "untestable": "PVT behavioural files are identical across participants and sessions"}
                continue
            f = lambda rr, key=key: (lambda c: rho([t["x"] for t in c], [t["y"] for t in c]))(centred(rr, key))  # noqa: E731
            ci = clusterboot(base, f); v = f(base)
            res[name] = {"n_sessions": n, "rho": round(v, 3), "ci9833": ci, "confirmed": bool((v <= thr and ci[1] < 0) if sgn < 0 else (v >= thr and ci[0] > 0))}
        h = res
        h["decision"] = ("replicated" if (h["H0_kss"]["confirmed"] and h["H2_dAglob_vs_dKSS"]["confirmed"] and (h["H3_Aglob_vs_median_rt"]["confirmed"] or h["H4_Aglob_vs_mean_recip"]["confirmed"]))
                         else "partial" if (h["H0_kss"]["confirmed"] and (h["H2_dAglob_vs_dKSS"]["confirmed"] or h["H3_Aglob_vs_median_rt"]["confirmed"] or h["H4_Aglob_vs_mean_recip"]["confirmed"]))
                         else "not_replicated")
        both = [r for r in sess if r["beg"].get("eligible") and r["end"].get("eligible")]
        res["descriptive"] = {"n_sessions_both_rec": len(both),
                              "mean_dG_a_end_minus_beg": round(float(np.mean([r["end"]["G_a"] - r["beg"]["G_a"] for r in both])), 4) if both else None,
                              "mean_dA_glob_end_minus_beg": round(float(np.mean([r["end"]["A_glob"] - r["beg"]["A_glob"] for r in both])), 4) if both else None,
                              "mean_A_glob_beg": round(float(np.mean([r["beg"]["A_glob"] for r in both])), 4) if both else None,
                              "rho_dApc1_vs_dKSS": round(rho([r["end"]["A_pc1"] - r["beg"]["A_pc1"] for r in h2], [r["kss1"] - r["kss0"] for r in h2]), 3) if h2 else None,
                              "mean_pvt_lapse_prop": round(float(np.mean([r["pvt"]["lapse_prop"] for r in sess if "lapse_prop" in r.get("pvt", {})])), 4),
                              "mean_pvt_median_rt": round(float(np.mean([r["pvt"]["median_rt"] for r in sess if "median_rt" in r.get("pvt", {})])), 1)}
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
