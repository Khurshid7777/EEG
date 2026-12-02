"""Increment 108 (pre-registered: docs/preregistration_increment108.md): state-change detector vs sleep transitions (HMC) and seizure onsets (Siena).

    PYTHONPATH=src:scripts python scripts/run_state_change_prereg108.py hmc-features dev|test OUT_DIR [--workers 4]
    PYTHONPATH=src:scripts python scripts/run_state_change_prereg108.py dev OUT_DIR OUT_THETA.json
    PYTHONPATH=src:scripts python scripts/run_state_change_prereg108.py test OUT_DIR THETA.json OUT.json
"""
import glob
import gzip
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_hmc_sleep as hmc  # noqa: E402

WIN = 10.0
GRID = [0.5, 0.75, 1.0, 1.5, 2.0]
TOL_SLEEP, TOL_SZ, FAR_SZ = 60.0, 30.0, 120.0
CLASS = {0: "W", 1: "light", 2: "light", 3: "deep", 4: "REM"}


def split():
    recs = hmc.records()
    order = [recs[i] for i in np.random.default_rng(7).permutation(len(recs))]
    return {"dev": order[:15], "test": order[15:40]}


def hmc_features(rec, outdir):
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer3_features.regional import regional_series
    from neurolens.layer3_features.state_change import features_from_series
    dst = Path(outdir) / f"hmc_{rec}.json.gz"
    if dst.exists():
        return rec, "cached"
    try:
        lab = dict(hmc._scoring(rec))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / f"{rec}.edf"
            hmc._curl(f"{hmc.BASE}/recordings/{rec}.edf", p)
            sig = ingest(p)
        ser = regional_series(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, win_s=WIN, max_windows=10 ** 6)
        F, art, names = features_from_series(ser)
        n_ep = int(sig.signal.shape[1] / sig.sampling_rate_hz // 30)
        cls = [CLASS.get(lab.get(e), None) for e in range(n_ep)]
        with gzip.open(dst, "wt") as fh:
            json.dump({"rec": rec, "win_s": ser["win_s"], "F": np.round(F, 4).tolist(), "art": art.tolist(), "names": names, "classes": cls, "duration_s": float(sig.signal.shape[1] / sig.sampling_rate_hz)}, fh)
        return rec, "ok"
    except Exception as exc:  # noqa: BLE001
        return rec, "error:" + repr(exc)[:120]


def true_boundaries_sleep(cls):
    """Times (s) of class changes between 30-s epochs where both neighbouring runs last >= 4 epochs; first/last 5 min excluded."""
    n = len(cls)
    runs = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and cls[j + 1] == cls[i] and cls[i] is not None:
            j += 1
        runs.append((i, j, cls[i])); i = j + 1
    out = []
    for (a, b, c1), (a2, b2, c2) in zip(runs, runs[1:]):
        if c1 is None or c2 is None or c1 == c2:
            continue
        if (b - a + 1) >= 4 and (b2 - a2 + 1) >= 4:
            t = (b + 1) * 30.0
            if 300.0 <= t <= n * 30.0 - 300.0:
                out.append(t)
    return out


def match(true_t, det_t, tol):
    """Greedy one-to-one nearest matching within tol; returns (matched_true, matched_det)."""
    pairs = sorted(((abs(a - b), i, j) for i, a in enumerate(true_t) for j, b in enumerate(det_t) if abs(a - b) <= tol))
    ut, ud, mt, md = set(), set(), 0, 0
    for _, i, j in pairs:
        if i in ut or j in ud:
            continue
        ut.add(i); ud.add(j); mt += 1; md += 1
    return mt, md


def load_hmc(outdir, recs):
    out = []
    for r in recs:
        f = Path(outdir) / f"hmc_{r}.json.gz"
        if f.exists():
            out.append(json.load(gzip.open(f, "rt")))
    return out


def eval_hmc(recs_data, theta):
    from neurolens.layer3_features.state_change import detect_state_changes
    rows = []
    for d in recs_data:
        F, art = np.array(d["F"]), np.array(d["art"], bool)
        det = detect_state_changes(F, art, theta)
        det_t = [b["t"] * d["win_s"] for b in det["boundaries"]]
        tr = true_boundaries_sleep(d["classes"])
        mt, md = match(tr, det_t, TOL_SLEEP)
        rows.append({"rec": d["rec"], "n_true": len(tr), "n_det": len(det_t), "mt": mt, "md": md, "dur_h": d["duration_s"] / 3600.0, "valid": det["valid"]})
    return rows


def micro(rows):
    nt, nd, mt, md = (sum(r[k] for r in rows) for k in ("n_true", "n_det", "mt", "md"))
    rec = mt / nt if nt else float("nan"); prec = md / nd if nd else float("nan")
    f1 = 2 * rec * prec / (rec + prec) if rec == rec and prec == prec and (rec + prec) > 0 else 0.0
    return rec, prec, f1


def boot_micro(rows, n=2000, seed=0):
    rng = np.random.default_rng(seed); idx = np.arange(len(rows)); R, P = [], []
    for _ in range(n):
        s = [rows[i] for i in rng.choice(idx, len(idx))]
        r, p, _ = micro(s); R.append(r); P.append(p)
    ci = lambda v: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]  # noqa: E731
    return ci(R), ci(P)


def null_hmc(recs_data, theta, n=1000, seed=0):
    from neurolens.layer3_features.state_change import detect_state_changes
    rng = np.random.default_rng(seed); R, P = [], []
    base = []
    for d in recs_data:
        det = detect_state_changes(np.array(d["F"]), np.array(d["art"], bool), theta)
        base.append((len(det["boundaries"]), true_boundaries_sleep(d["classes"]), d["duration_s"]))
    for _ in range(n):
        mt = nt = md = nd = 0
        for k, tr, dur in base:
            det_t = list(rng.uniform(0, dur, k)); a, b = match(tr, det_t, TOL_SLEEP)
            mt += a; md += b; nt += len(tr); nd += k
        R.append(mt / nt if nt else np.nan); P.append(md / nd if nd else np.nan)
    return float(np.nanmean(R)), float(np.nanmean(P))


# ------------------------------------------------------------------ Siena
FIX = {"PN01.edf": "PN01-1.edf", "PNO6-1.edf": "PN06-1.edf", "PNO6-2.edf": "PN06-2.edf", "PNO6-4.edf": "PN06-4.edf", "PN11-.edf": "PN11-1.edf"}


def siena_excerpts():
    """Seizure excerpts [onset-30 min, onset+30 min] and up to two seizure-free 60-min control excerpts per patient (>= 2 h from any seizure)."""
    from neurolens.datasets.siena import parse_siena_seizure_list
    exc = []
    for d in sorted(glob.glob("data/physionet/siena/PN*")):
        sub = os.path.basename(d)
        anns = parse_siena_seizure_list(open(glob.glob(d + "/Seizures-list-*.txt")[0]).read(), sub)
        by_file = {}
        for a in anns:
            by_file.setdefault(a.file, []).append(a)
        controls = 0
        for fkey, L in by_file.items():
            name = os.path.basename(fkey)
            path = Path(d) / FIX.get(name, name)
            if not path.exists():
                continue
            szs = sorted((x.onset_s, x.offset_s) for a in L for x in a.seizures)
            dur = float(L[0].duration_s)
            for on, off in szs:
                exc.append({"sub": sub, "path": str(path), "t0": max(0.0, on - 1800.0), "t1": min(dur, on + 1800.0), "sz": szs, "kind": "seizure", "onset": on, "offset": off})
            if controls < 2:
                for st in (600.0, max(600.0, dur - 4200.0)):
                    if controls >= 2:
                        break
                    if st + 3600.0 <= dur and all(abs(st - e) >= 7200.0 and abs(st + 3600.0 - e) >= 7200.0 for sz in szs for e in sz) and not any(c["path"] == str(path) and abs(c["t0"] - st) < 3600 for c in exc if c["kind"] == "control"):
                        exc.append({"sub": sub, "path": str(path), "t0": st, "t1": st + 3600.0, "sz": [], "kind": "control", "onset": None, "offset": None}); controls += 1
    return exc


def siena_features(ex):
    import pyedflib
    from neurolens.layer1_ingest.electrodes import is_eeg_channel, normalize_channel_name
    from neurolens.layer3_features.regional import regional_series
    from neurolens.layer3_features.state_change import features_from_series
    f = pyedflib.EdfReader(ex["path"])
    try:
        real_dur = float(f.getFileDuration())              # run 2: annotation durations can exceed the real file length -> never read past the end
        ex = {**ex, "t1": min(ex["t1"], real_dur)}
        if ex["t1"] - ex["t0"] < 600.0:
            raise ValueError(f"excerpt beyond the file end (file {real_dur:.0f} s, t0 {ex['t0']:.0f} s)")
        names, rows, fs = [], [], None
        for i in range(f.signals_in_file):
            lab = f.getLabel(i)
            if not is_eeg_channel(normalize_channel_name(lab)):          # technical fix: raw labels are 'EEG Fp1'
                continue
            sf = f.getSampleFrequency(i)
            fs = fs or sf
            if sf != fs:
                continue
            rows.append(f.readSignal(i, int(ex["t0"] * sf), int((ex["t1"] - ex["t0"]) * sf))); names.append(normalize_channel_name(lab))
    finally:
        f.close()
    ser = regional_series(np.array(rows), names, fs, win_s=WIN, max_windows=10 ** 6)
    F, art, _ = features_from_series(ser)
    return F, art, ser["win_s"], len(names)


def eval_siena(theta, cache):
    from neurolens.layer3_features.state_change import detect_state_changes
    rows = []
    for ex in cache:
        det = detect_state_changes(ex["F"], ex["art"], theta)
        det_t = [ex["t0"] + b["t"] * ex["win_s"] for b in det["boundaries"]]
        edges = [e for s in ex["sz"] for e in s]
        far = [t for t in det_t if all(abs(t - e) > FAR_SZ for e in edges)]
        span = ex["F"].shape[1] * ex["win_s"]
        excl = sum(max(0.0, min(off + FAR_SZ, ex["t0"] + span) - max(on - FAR_SZ, ex["t0"])) for on, off in ex["sz"])
        row = {"sub": ex["sub"], "kind": ex["kind"], "n_far": len(far), "hours_nonsz": max(span - excl, 0.0) / 3600.0, "valid": det["valid"], "n_ch": ex["n_ch"]}
        if ex["kind"] == "seizure":
            mt, _ = match([ex["onset"]], det_t, TOL_SZ)
            moff, _ = match([ex["offset"]], det_t, TOL_SZ)
            row.update({"onset": ex["onset"], "dur_sz": ex["offset"] - ex["onset"], "detected_onset": mt, "detected_offset": moff})
        rows.append(row)
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "hmc-features":
        which, outdir = sys.argv[2], sys.argv[3]
        os.makedirs(outdir, exist_ok=True)
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
        recs = split()[which]
        with ProcessPoolExecutor(w) as ex:
            for r, st in ex.map(hmc_features, recs, [outdir] * len(recs)):
                print(r, st, flush=True)
    elif cmd == "dev":
        outdir = sys.argv[2]
        data = load_hmc(outdir, split()["dev"])
        res = {"n_dev_records": len(data), "grid": {}}
        for th in GRID:
            rows = eval_hmc(data, th); r, p, f1 = micro(rows)
            res["grid"][str(th)] = {"recall": round(r, 3), "precision": round(p, 3), "f1": round(f1, 3), "n_true": sum(x["n_true"] for x in rows), "n_det": sum(x["n_det"] for x in rows)}
        best = max(GRID, key=lambda t: (res["grid"][str(t)]["f1"], t))                      # ties -> larger theta
        res["theta"] = best
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    else:
        from neurolens.evaluation.prereg import clopper_pearson
        outdir, theta = sys.argv[2], json.load(open(sys.argv[3]))["theta"]
        data = load_hmc(outdir, split()["test"])
        rows = eval_hmc(data, theta); r, p, f1 = micro(rows); cir, cip = boot_micro(rows); nr, npr = null_hmc(data, theta)
        res = {"theta": theta, "H1": {"n_records": len(rows), "n_true": sum(x["n_true"] for x in rows), "n_det": sum(x["n_det"] for x in rows), "recall": round(r, 3), "recall_ci95": cir,
                                      "precision": round(p, 3), "precision_ci95": cip, "f1": round(f1, 3), "null_recall": round(nr, 3), "null_precision": round(npr, 3),
                                      "recall_minus_null": round(r - nr, 3), "detections_per_hour": round(sum(x["n_det"] for x in rows) / sum(x["dur_h"] for x in rows), 2)}}
        res["H1"]["confirmed"] = bool(r >= 0.70 and p >= 0.50 and cir[0] >= 0.60 and cip[0] >= 0.40 and (r - nr) >= 0.20)
        # per transition type (secondary)
        cache = []
        for ex in siena_excerpts():
            try:
                F, art, ws, nch = siena_features(ex)
                cache.append({**ex, "F": F, "art": art, "win_s": ws, "n_ch": nch})
            except Exception as exc:  # noqa: BLE001
                print("siena error", ex["sub"], ex["kind"], repr(exc)[:120])
        srows = eval_siena(theta, cache)
        sz = [x for x in srows if x["kind"] == "seizure" and x["dur_sz"] >= 30.0]
        k = sum(x["detected_onset"] for x in sz)
        ci = [round(float(v), 3) for v in clopper_pearson(k, len(sz))]
        hrs = sum(x["hours_nonsz"] for x in srows); nfar = sum(x["n_far"] for x in srows)
        res["H2"] = {"n_seizures_ge30s": len(sz), "detected_onsets": k, "recall": round(k / len(sz), 3), "recall_ci95": ci, "false_boundaries_per_hour": round(nfar / hrs, 2), "hours_nonseizure": round(hrs, 2),
                     "n_excerpts": len(srows), "n_control_excerpts": sum(1 for x in srows if x["kind"] == "control"), "invalid_excerpts": sum(1 for x in srows if not x["valid"]),
                     "secondary": {"n_short_lt30s": sum(1 for x in srows if x["kind"] == "seizure" and x["dur_sz"] < 30), "short_detected": sum(x["detected_onset"] for x in srows if x["kind"] == "seizure" and x["dur_sz"] < 30),
                                   "offset_recall_ge30s": round(sum(x["detected_offset"] for x in sz) / len(sz), 3), "by_patient": {s: [sum(x["detected_onset"] for x in sz if x["sub"] == s), sum(1 for x in sz if x["sub"] == s)] for s in sorted({x["sub"] for x in sz})}}}
        res["H2"]["confirmed"] = bool(k / len(sz) >= 0.80 and ci[0] >= 0.65 and nfar / hrs <= 3.0)
        h1, h2 = res["H1"]["confirmed"], res["H2"]["confirmed"]
        res["decision"] = "labelled_episodes_everywhere" if (h1 and h2) else "labelled_episodes_sleep_only" if h1 else "labelled_episodes_monitoring_only" if h2 else "indicator_only"
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
