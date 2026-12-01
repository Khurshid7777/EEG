"""Increment 102 (pre-registered: docs/preregistration_increment102.md): common alpha vs EOG slow-eye-movement index, HMC.

    PYTHONPATH=src python scripts/run_vigilance_prereg102.py run OUT.jsonl [--workers 4]
    PYTHONPATH=src python scripts/run_vigilance_prereg102.py assess OUT.jsonl OUT.json
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_hmc_sleep as hmc  # noqa: E402

TARGET = 50
WIN_S, EPOCH_S = 4.0, 30.0
BANDS = {"alpha": (8.0, 12.0), "delta": (1.0, 4.0), "theta": (4.0, 8.0), "beta": (12.0, 30.0)}
CH = ["F4", "C4", "C3", "O2"]          # frontal R, central R, central L, occipital R
MAX_PTP_UV, EOG_PTP_UV = 200.0, 1000.0
MIN_CLEAN_WIN, MIN_EPOCHS, MIN_WIN_PER_EPOCH = 40, 8, 4


def one(rec):
    from neurolens.layer1_ingest.registry import ingest
    try:
        lab = dict(hmc._scoring(rec))
        n2 = [e for e, c in lab.items() if c == 2]
        if not n2:
            return {"record": rec, "eligible": False, "why": "no_N2"}
        last = min(n2)
        epochs = [e for e in range(0, last) if lab.get(e) in (0, 1)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / f"{rec}.edf"
            hmc._curl(f"{hmc.BASE}/recordings/{rec}.edf", p)
            sig = ingest(p)
        names = [n.upper() for n in sig.channel_names]
        fs = float(sig.sampling_rate_hz)
        X = np.array([sig.signal[names.index(c)] for c in CH], float)
        e1, e2 = sig.signal[names.index("EOG E1")].astype(float), sig.signal[names.index("EOG E2")].astype(float)
        nw = int(WIN_S * fs); ne = int(EPOCH_S * fs); wpe = int(EPOCH_S // WIN_S)         # 7 windows per epoch
        recs = []    # (epoch, window-in-epoch, alpha[4], nonalpha)
        for e in epochs:
            for k in range(wpe):
                a = e * ne + k * nw
                if a + nw > X.shape[1]:
                    continue
                x = X[:, a:a + nw]
                if (np.ptp(x, axis=1) > MAX_PTP_UV).any() or not np.isfinite(x).all():
                    continue
                f, pw = welch(x, fs=fs, nperseg=nw, axis=-1)
                band = lambda lo, hi: pw[:, (f >= lo) & (f < hi)].sum(axis=1)  # noqa: E731
                al = np.log10(band(*BANDS["alpha"]) + 1e-12)
                na = np.log10((band(*BANDS["delta"]) + band(*BANDS["theta"]) + band(*BANDS["beta"])) + 1e-12).mean()
                recs.append((e, k, al, na))
        if len(recs) < MIN_CLEAN_WIN:
            return {"record": rec, "eligible": False, "why": f"clean_windows<{MIN_CLEAN_WIN}:{len(recs)}"}
        A = np.array([r[2] for r in recs]).T                        # 4 x windows
        ev, vec = np.linalg.eigh(np.cov(A))
        v = vec[:, -1] * (1.0 if vec[:, -1].sum() >= 0 else -1.0)
        score = v @ (A - A.mean(axis=1, keepdims=True))
        z = (score - score.mean()) / (score.std() + 1e-12)
        ep = np.array([r[0] for r in recs])
        out_e = []
        for e in epochs:
            m = ep == e
            if m.sum() < MIN_WIN_PER_EPOCH:
                continue
            s_e = np.nan
            seg = (e1 - e2)[e * ne:(e + 1) * ne]
            if len(seg) == ne and np.ptp(seg) <= EOG_PTP_UV and np.isfinite(seg).all():
                ff, pp = welch(seg, fs=fs, nperseg=ne)
                s_e = float(np.log10(pp[(ff >= 0.2) & (ff < 0.8)].sum() + 1e-12))
            out_e.append({"e": int(e), "stage": int(lab[e]), "C": float(z[m].mean()), "N": float(np.mean([recs[i][3] for i in np.flatnonzero(m)])), "S": s_e})
        if len(out_e) < MIN_EPOCHS:
            return {"record": rec, "eligible": False, "why": f"epochs<{MIN_EPOCHS}:{len(out_e)}"}
        return {"record": rec, "eligible": True, "n_clean_windows": len(recs), "pc1_share": float(ev[-1] / ev.sum()), "epochs": out_e}
    except Exception as exc:  # noqa: BLE001
        return {"record": rec, "eligible": False, "why": "error:" + repr(exc)[:120]}


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) >= 3 and np.std(a) > 0 and np.std(b) > 0 else np.nan


def partial(a, b, c):
    rab, rac, rbc = corr(a, b), corr(a, c), corr(b, c)
    d = np.sqrt(max(1e-12, (1 - rac ** 2) * (1 - rbc ** 2)))
    return (rab - rac * rbc) / d


def boot_ci(vals, kind, n=2000, seed=0):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    lo, hi = (0.85, 99.15) if kind == "z983" else (2.5, 97.5)
    return float(np.percentile(m, lo)), float(np.percentile(m, hi))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        out = Path(sys.argv[2])
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
        order = hmc.records()
        order = [order[i] for i in np.random.default_rng(0).permutation(len(order))]
        done, n_ok = {}, 0
        if out.exists():
            for l in out.read_text().splitlines():
                r = json.loads(l); done[r["record"]] = r; n_ok += bool(r["eligible"])
        with ProcessPoolExecutor(w) as ex, open(out, "a") as fh:
            i = 0
            while n_ok < TARGET and i < len(order):
                chunk = [r for r in order[i:i + w] if r not in done]
                i += w
                for r in ex.map(one, chunk):
                    done[r["record"]] = r; n_ok += bool(r["eligible"])
                    fh.write(json.dumps(r) + "\n"); fh.flush()
                    if n_ok >= TARGET:
                        break
    else:
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        ok = [r for r in rows if r["eligible"]]
        order = {r: i for i, r in enumerate([x["record"] for x in rows])}
        ok = ok[:TARGET]
        H1, H2, H3, H4, sdev = [], [], [], [], []
        for r in ok:
            E = r["epochs"]
            C = np.array([e["C"] for e in E]); S = np.array([e["S"] for e in E]); N = np.array([e["N"] for e in E]); st = np.array([e["stage"] for e in E])
            w_, n1 = C[st == 0], C[st == 1]
            if len(w_) >= 3 and len(n1) >= 3:
                H1.append(n1.mean() - w_.mean())
            m = np.isfinite(S)
            sdev.append(float(np.std(S[m])) if m.sum() >= 3 else np.nan)
            if m.sum() >= MIN_EPOCHS:
                H2.append(np.arctanh(np.clip(corr(C[m], S[m]), -0.999, 0.999)))
                H3.append(np.arctanh(np.clip(partial(C[m], S[m], N[m]), -0.999, 0.999)))
            mw = m & (st == 0)
            if mw.sum() >= MIN_EPOCHS:
                H4.append(np.arctanh(np.clip(corr(C[mw], S[mw]), -0.999, 0.999)))
        clean = lambda v: [x for x in v if np.isfinite(x)]  # noqa: E731
        H1, H2, H3, H4 = clean(H1), clean(H2), clean(H3), clean(H4)
        res = {"n_eligible_used": len(ok), "n_processed": len(rows),
               "ineligible_reasons": {k: sum(1 for r in rows if not r["eligible"] and r["why"].startswith(k)) for k in ("no_N2", "clean_windows", "epochs", "error")},
               "S_noise_check": {"records_with_S_sd_lt_0.05": int(np.sum(np.array(sdev) < 0.05)), "records": len(sdev),
                                 "median_S_sd": round(float(np.nanmedian(sdev)), 3)}}
        lo, hi = boot_ci(H1, "95"); res["H1"] = {"n": len(H1), "mean_N1_minus_W_z": round(float(np.mean(H1)), 3), "ci95": [round(lo, 3), round(hi, 3)]}
        res["H1"]["confirmed"] = bool(np.mean(H1) <= -0.30 and hi <= -0.15)
        for name, v, thr_m, thr_u in (("H2", H2, -0.15, -0.10), ("H3", H3, -0.10, -0.05), ("H4", H4, -0.10, -0.05)):
            lo, hi = boot_ci(v, "z983"); m_ = float(np.tanh(np.mean(v)))
            res[name] = {"n": len(v), "mean_r": round(m_, 3), "ci983": [round(float(np.tanh(lo)), 3), round(float(np.tanh(hi)), 3)]}
            res[name]["confirmed"] = bool(m_ <= thr_m and np.tanh(hi) <= thr_u)
        res["S_uninformative_rule"] = bool(res["S_noise_check"]["records_with_S_sd_lt_0.05"] > 0.5 * res["S_noise_check"]["records"])
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
