"""Increment 119 (pre-registered: docs/preregistration_increment119.md): target-cell statistic for delta (10 cells).

    PYTHONPATH=src:scripts python scripts/run_prereg119_delta_target.py run OUT.jsonl [--workers 3]       # ds003768 W -> N2 pairs
    PYTHONPATH=src:scripts python scripts/run_prereg119_delta_target.py assess COG.jsonl D148.jsonl D5620.jsonl D3768.jsonl OUT.json
"""
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cogbci_prereg111 as r111  # noqa: E402
import run_prereg113_between_session as r113  # noqa: E402
import run_prereg115_posterior_max as r115  # noqa: E402

BASE = "https://s3.amazonaws.com/openneuro.org/ds003768"
REG = ["frontal", "central", "temporal", "parietal", "occipital"]
DELTA = [(g, s, "delta") for g in REG for s in "LR"]
K = len(DELTA)
ZSTAR = float(norm.ppf((1 + 0.95 ** (1.0 / K)) / 2))
R2 = float(np.sqrt(2.0))
RUNS = ["task-rest_run-1", "task-rest_run-2"] + [f"task-sleep_run-{i}" for i in range(1, 9)]
NCH, FS_TARGET, BLOCK_S = 32, 500, 60.0
DROP = {"EOG", "ECG"}


# ----------------------------------------------------------------------------------- selection of blocks (pure, testable)
def parse_stages(text):
    """-> {run: {epoch_start_s: label}} from the sleep-stage file. Two layouts occur: sub-01 has 4 columns (subject, session, epoch, stage),
    sub-02..33 have 3 (session, epoch, stage); a separator before the label can be a space instead of a tab (one line, sub-32).
    Labels are kept verbatim, e.g. 'W', '2', '1 (uncertain)'."""
    out = {}
    for ln in text.replace("\r", "\n").split("\n"):
        m = re.match(r"^(?:\d+\t)?(task-[^\t ]+)\t(\d+)[\t ](.+)$", ln.strip("\n"))
        if m:
            out.setdefault(m.group(1), {})[int(m.group(2))] = m.group(3).strip()
    return out


def blocks(epochs, label):
    """Start times (s) of blocks of two consecutive 30-s epochs, both exactly ``label``, start multiple of 30."""
    return [t for t in sorted(epochs) if t % 30 == 0 and epochs.get(t) == label and epochs.get(t + 30) == label]


def pick_pair(stages):
    """First run (order RUNS) with a W block and a later N2 block; -> (run, t_W, t_N2) or None."""
    for run in RUNS:
        ep = stages.get(run)
        if not ep:
            continue
        w, n2 = blocks(ep, "W"), blocks(ep, "2")
        if not w:
            continue
        later = [t for t in n2 if t >= w[0] + 60]
        if later:
            return run, w[0], later[0]
    return None


# ----------------------------------------------------------------------------------- data (ds003768)
def _dl(url, dest, rng=None):
    cmd = ["curl", "-sSfL", "--retry", "5", "--retry-delay", "4", "-o", str(dest)] + (["-r", rng] if rng else []) + [url]
    subprocess.run(cmd, check=True)


def load_block(sub, run, start_s):
    from scipy.signal import decimate

    from neurolens.layer1_ingest.brainvision import parse_header
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.config_loader import load_configs
    from run_prereg112_retest import series_of
    stem = f"sub-{sub:02d}_{run}_eeg"
    with tempfile.TemporaryDirectory() as d:
        for ext in ("vhdr", "vmrk"):
            _dl(f"{BASE}/sub-{sub:02d}/eeg/{stem}.{ext}", Path(d) / f"{stem}.{ext}")
        h = parse_header(Path(d) / f"{stem}.vhdr")
        bps = NCH * 2
        a = int(round(start_s * h["fs"])) * bps
        b = a + int(round(BLOCK_S * h["fs"])) * bps - 1
        _dl(f"{BASE}/sub-{sub:02d}/eeg/{stem}.eeg", Path(d) / f"{stem}.eeg", f"{a}-{b}")
        sig = ingest(Path(d) / f"{stem}.vhdr")
    keep = [i for i, n in enumerate(sig.channel_names) if n.upper() not in DROP]
    q = int(round(sig.sampling_rate_hz / FS_TARGET))
    x = np.asarray(sig.signal)[keep]
    x = decimate(x, q, ftype="fir", zero_phase=True, axis=1) if q > 1 else x
    sig = sig.model_copy(update={"signal": x.astype(np.float32), "sampling_rate_hz": sig.sampling_rate_hz / q,
                                 "channel_names": [sig.channel_names[i] for i in keep], "duration_s": x.shape[1] / (sig.sampling_rate_hz / q)})
    sig = apply_filters(sig, load_configs().filters)
    return series_of(sig, 4.0, t_max=BLOCK_S, min_clean=12)


def one(sub):
    from run_prereg118_sedation import _pair
    row = {"sub": sub, "kind": "SLEEP"}
    try:
        txt = subprocess.run(["curl", "-sSfL", f"{BASE}/sourcedata/sub-{sub:02d}-sleep-stage.tsv"], capture_output=True, text=True, check=True).stdout
        pick = pick_pair(parse_stages(txt))
        if not pick:
            return {**row, "error": "no W block followed by an N2 block in any run"}
        run, tw, tn = pick
        A, B = load_block(sub, run, tw), load_block(sub, run, tn)
        return {**_pair(sub, "SLEEP", A, B, 0), "run": run, "t_w": tw, "t_n2": tn}
    except Exception as exc:  # noqa: BLE001
        return {**row, "error": repr(exc)[:150]}


# ----------------------------------------------------------------------------------- assessment (offline)
def zvec(cells, sd):
    by = {r113.key(c): c["d_log10"] for c in cells}
    if any(k not in by or k not in sd for k in DELTA):
        return None
    return np.array([by[k] / (R2 * sd[k]) for k in DELTA])


def sd_config():
    c = json.load(open(Path(__file__).resolve().parents[1] / "configs/norms/between_session_variability_v1.json"))["table"]
    return {k: c["|".join(k)]["sd_w"] for k in DELTA}


def sd_from_sessions(S, persons):
    out = {}
    for k in DELTA:
        X = [[S[p][s][k] for s in sorted(S[p]) if k in S[p][s]] for p in persons]
        X = np.array([x for x in X if len(x) == 3])
        if len(X) < 8:
            return None
        out[k] = float(np.sqrt(np.mean(X.var(axis=1, ddof=1))))
    return out


def rates(rows, kind, sd, stat, thr, subs=None, variant=None):
    per = {}
    for r in rows:
        if r.get("kind") != kind or not r.get("cells"):
            continue
        if variant is not None and r.get("variant", "full") != variant:
            continue
        sub = int(str(r["sub"]).split("-")[-1])
        if subs is not None and sub not in subs:
            continue
        z = zvec(r["cells"], sd)
        if z is not None:
            per.setdefault(sub, []).append(stat(z) > thr)
    return {s: float(np.mean(v)) for s, v in per.items()}


def assess(cog, d148, d5620, d3768):
    res = {"zstar": round(ZSTAR, 4), "k": K}
    sd = sd_config()
    mx = lambda z: float(np.max(np.abs(z)))  # noqa: E731
    up = lambda z: float(np.max(z))  # noqa: E731
    res["T1"] = r115.block(rates(cog, "N_EC", sd, mx, ZSTAR), "coverage", 0.85, 0.90)
    S60, bad = r113.sessions(d148, "s60")
    res["integrity_ds004148_s60"] = bad
    odd = [p for p in S60 if p % 2 == 1]
    even = {p for p in S60 if p % 2 == 0}
    sd_odd = sd_from_sessions(S60, odd)
    res["T2"] = r115.block(rates(d148, "N_EC", sd_odd, mx, ZSTAR, even, "s60"), "coverage", 0.85, 0.90) if sd_odd else {"evaluable": False}
    res["T3"] = r115.block(rates(d5620, "SED", sd, mx, ZSTAR), "sens", 0.70, 0.80, 12)
    res["T4"] = r115.block(rates(d3768, "SLEEP", sd, mx, ZSTAR), "sens", 0.40, 0.60, 12)
    desc = {"ds003768_pairs": {"n_rows": len(d3768), "n_with_cells": sum(1 for r in d3768 if r.get("cells")),
                               "errors": sorted({str(r.get("error"))[:60] for r in d3768 if r.get("error")})[:5]}}
    for name, rows, kind in (("COG_N_EC", cog, "N_EC"), ("ds005620_SED", d5620, "SED"), ("ds003768_SLEEP", d3768, "SLEEP")):
        desc[name] = {"up_only_flag": r115.block(rates(rows, kind, sd, up, ZSTAR), "sens", 0, 0).get("mean"),
                      "two_sided_flag": r115.block(rates(rows, kind, sd, mx, ZSTAR), "sens", 0, 0).get("mean")}
    dd = []
    for r in d3768:
        if r.get("cells"):
            by = {r113.key(c): c["d_log10"] for c in r["cells"]}
            if all(k in by for k in DELTA):
                dd.append(np.mean([by[k] for k in DELTA]))
    if dd:
        desc["ds003768_delta_mean_d"] = round(float(np.mean(dd)), 3)
        desc["ds003768_frac_delta_up"] = round(float(np.mean(np.array(dd) > 0)), 3)
        desc["ds003768_E_delta"] = round(float(abs(np.mean(dd)) / (R2 * np.sqrt(np.mean([v ** 2 for v in sd.values()])))), 3)
    res["descriptive"] = desc
    ok = lambda k: res[k].get("evaluable", False) and res[k].get("ok", False)  # noqa: E731
    cov = ok("T1") and ok("T2")
    res["decision"] = "delta_line_allowed" if cov and ok("T3") and ok("T4") else "coverage_only" if cov else "not_introduced"
    return res


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(workers) as ex, open(sys.argv[2], "w") as f:
            for row in ex.map(one, range(1, 34)):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    else:
        rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]  # noqa: E731
        res = assess(rd(sys.argv[2]), rd(sys.argv[3]), rd(sys.argv[4]), rd(sys.argv[5]))
        Path(sys.argv[6]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
