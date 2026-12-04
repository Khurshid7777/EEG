"""Increment 118 (pre-registered: docs/preregistration_increment118.md): strong state change (propofol sedation, ds005620).

    PYTHONPATH=src:scripts python scripts/run_prereg118_sedation.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src:scripts python scripts/run_prereg118_sedation.py assess OUT.jsonl OUT.json
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cogbci_prereg111 as r111  # noqa: E402
import run_prereg113_between_session as r113  # noqa: E402
import run_prereg115_posterior_max as r115  # noqa: E402

BASE = "https://s3.amazonaws.com/openneuro.org/ds005620"
SUBS = [1010, 1016, 1017, 1022, 1024, 1033, 1036, 1045, 1046, 1054, 1055, 1057, 1060, 1061, 1062, 1064, 1067, 1068, 1071, 1074]   # 1037 excluded (no sedation)
DROP = {"VEOG", "HEOG", "EMG"}
FS_TARGET, T_MAX = 500, 60.0
CELLS, ZSTAR = r115.CELLS, r115.ZSTAR


def _dl(url, dest, nbytes=None):
    cmd = ["curl", "-sSfL", "--retry", "5", "--retry-delay", "4", "-o", str(dest)]
    if nbytes:
        cmd += ["-r", f"0-{nbytes - 1}"]
    subprocess.run(cmd + [url], check=True)


def load(sub, task, acq, run=None, partial=False):
    """Product-style series (4-s windows, first 60 s) of one ds005620 record; (None, info) if not eligible."""
    from scipy.signal import decimate

    from neurolens.layer1_ingest.brainvision import parse_header
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.config_loader import load_configs
    stem = f"sub-{sub}_task-{task}_acq-{acq}" + (f"_run-{run}" if run else "")
    with tempfile.TemporaryDirectory() as d:
        for ext in ("vhdr", "vmrk"):
            _dl(f"{BASE}/sub-{sub}/eeg/{stem}_eeg.{ext}", Path(d) / f"{stem}_eeg.{ext}")
        h = parse_header(Path(d) / f"{stem}_eeg.vhdr")
        nbytes = int(h["fs"] * T_MAX) * h["n_channels"] * 4 if partial else None
        _dl(f"{BASE}/sub-{sub}/eeg/{stem}_eeg.eeg", Path(d) / f"{stem}_eeg.eeg", nbytes)
        sig = ingest(Path(d) / f"{stem}_eeg.vhdr")
    keep = [i for i, n in enumerate(sig.channel_names) if n.upper() not in DROP]
    q = int(round(sig.sampling_rate_hz / FS_TARGET))
    x = decimate(np.asarray(sig.signal)[keep, : int(T_MAX * sig.sampling_rate_hz)], q, ftype="fir", zero_phase=True, axis=1) if q > 1 else np.asarray(sig.signal)[keep]
    sig = sig.model_copy(update={"signal": x.astype(np.float32), "sampling_rate_hz": sig.sampling_rate_hz / q,
                                 "channel_names": [sig.channel_names[i] for i in keep], "duration_s": x.shape[1] / (sig.sampling_rate_hz / q)})
    sig = apply_filters(sig, load_configs().filters)
    from run_prereg112_retest import series_of
    return series_of(sig, 4.0, t_max=T_MAX, min_clean=12)


def _pair(sub, kind, A, B, run):
    from neurolens.outputs.phase4 import compare_series
    (sa, ia), (sb, ib) = A, B
    row = {"sub": sub, "kind": kind, "variant": "s60", "i": 0, "j": run, "ia": ia, "ib": ib}
    if sa is not None and sb is not None:
        try:
            c = compare_series(sa, sb)
            row["cells"], row["warnings"] = c["cells"], c["warnings"]
            row["shared_channels"] = len(c.get("shared_channels", []))
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)[:100]
    return row


def one(sub):
    out = []
    try:
        A = load(sub, "awake", "EC", partial=True)
        try:
            EO = load(sub, "awake", "EO", partial=True)
            out.append(_pair(sub, "C", A, EO, 0))
        except Exception as exc:  # noqa: BLE001
            out.append({"sub": sub, "kind": "C", "error": repr(exc)[:100]})
        for run in (1, 2, 3):
            for kind, task, part in (("SED", "sed2", False), ("SEDR", "sed", True)):
                try:
                    B = load(sub, task, "rest", run=run, partial=part)
                except Exception as exc:  # noqa: BLE001
                    if "404" in repr(exc):
                        continue
                    out.append({"sub": sub, "kind": kind, "j": run, "error": repr(exc)[:100]})
                    continue
                out.append(_pair(sub, kind, A, B, run))
    except Exception as exc:  # noqa: BLE001
        out.append({"sub": sub, "kind": "error", "error": repr(exc)[:150]})
    return out


def sd_config():
    c = json.load(open(Path(__file__).resolve().parents[1] / "configs/norms/between_session_variability_v1.json"))
    return {k: c["table"]["|".join(k)]["sd_w"] for k in CELLS}


def per_sub(rows, kind):
    d = {}
    for r in rows:
        if r.get("kind") == kind and r.get("cells"):
            d.setdefault(int(str(r["sub"]).split("-")[-1]), []).append(r)
    return d


def flag_block(rows, kind, sd, thr=ZSTAR, pt=0.80, lo=0.70):
    per = r115.per_participant(rows, kind, sd, lambda z: float(np.max(np.abs(z))))
    return r115.block(r115.flag_rate(per, thr), "sens", lo, pt, 12)


def mean_d(rows, kind, pred):
    out = {}
    for s, rs in per_sub(rows, kind).items():
        out[s] = float(np.mean([np.mean([c["d_log10"] for c in r["cells"] if pred(c)]) for r in rs]))
    return out


def assess(rows):
    sd = sd_config()
    res = {"zstar": round(ZSTAR, 4), "n_rows": {k: len(per_sub(rows, k)) for k in ("SED", "SEDR", "C")}}
    res["S1"] = flag_block(rows, "SED", sd)
    res["S2"] = flag_block(rows, "SEDR", sd)
    pooled = float(np.sqrt(np.mean([v ** 2 for v in sd.values()])))
    post = lambda c: c["region"] in r111.POST and c["band"] == "alpha"  # noqa: E731
    desc = {"sd_w_pooled": round(pooled, 4)}
    for k in ("C", "SED", "SEDR"):
        dp = mean_d(rows, k, post)
        if dp:
            v = np.array(list(dp.values()))
            desc[k] = {"n": len(v), "mean_D_post_alpha": round(float(v.mean()), 3),
                       "E": round(float(abs(v.mean()) / (np.sqrt(2) * pooled)), 3),
                       "flag_Zmax": flag_block(rows, k, sd, pt=0, lo=0).get("mean"),
                       "flag_1.96": flag_block(rows, k, sd, thr=1.96, pt=0, lo=0).get("mean"),
                       "frac_post_alpha_neg": round(float(np.mean(v < 0)), 3),
                       "frac_delta_pos": round(float(np.mean(np.array(list(mean_d(rows, k, lambda c: c["band"] == "delta").values())) > 0)), 3),
                       "frac_frontal_alpha_pos": round(float(np.mean(np.array(list(mean_d(rows, k, lambda c: c["region"] == "frontal" and c["band"] == "alpha").values())) > 0)), 3)}
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", False) and res[k].get("ok", False)  # noqa: E731
    res["conclusion"] = "snr_limit_supported" if ok("S1") else "strong_state_not_flagged" if res["S1"].get("evaluable") else "not_evaluable"
    res["S2_confirms"] = ok("S2")
    return res


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(workers) as ex, open(sys.argv[2], "w") as f:
            for rows in ex.map(one, SUBS):
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
    else:
        rd = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        res = assess(rd)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
