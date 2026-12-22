"""Increment 149 (docs/preregistration_increment149.md): blinded 10-s windows for muscle-noise annotation.

Usage: python scripts/make_annotation149.py OUT.html   (the key is written to docs/annotation149_key.json)
Data: CHB-MIT (PhysioNet, ODC-BY 1.0) and Siena Scalp EEG (PhysioNet, CC BY 4.0).
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurolens.layer1_ingest.registry import ingest  # noqa: E402
from neurolens.layer3_features.regional import canonical  # noqa: E402
from neurolens.outputs.quality import CODES, quality_map  # noqa: E402

RECORDS = ["chbmit/chb01/chb01_01.edf", "chbmit/chb02/chb02_01.edf", "chbmit/chb03/chb03_01.edf", "chbmit/chb05/chb05_01.edf",
           "chbmit/chb08/chb08_02.edf", "siena/PN01/PN01-1.edf", "siena/PN03/PN03-1.edf", "siena/PN03/PN03-2.edf",
           "chbmit/chb06/chb06_01.edf", "chbmit/chb06/chb06_05.edf", "chbmit/chb06/chb06_13.edf", "chbmit/chb06/chb06_18.edf"]
EDGES = [0, 3, 5, 8, 15, np.inf]
PER_STRATUM, REPEATS, WIN_S, OUT_FS, MAX_S, SEED = 40, 20, 10, 256, 3600, 149


def load(rel):
    s = ingest(ROOT / "data/physionet" / rel)
    fs = float(s.sampling_rate_hz)
    x = np.asarray(s.signal, float)
    if rel.startswith("siena"):
        x = x[:, : int(MAX_S * fs)].copy()
    return x, list(s.channel_names), fs


def band_rms(w, fs):
    """30-45 Hz RMS (uV) of a window, same estimator as the quality map (2-s Hann segments, 50 % overlap)."""
    seg = int(2 * fs)
    f = np.fft.rfftfreq(seg, 1 / fs)
    hann = np.hanning(seg)
    s = np.stack([w[a:a + seg] for a in range(0, len(w) - seg + 1, seg // 2)])
    p = (np.abs(np.fft.rfft((s - s.mean(axis=1, keepdims=True)) * hann, axis=1)) ** 2).mean(axis=0)
    rms = float(np.sqrt(2 * p[(f >= 30) & (f <= 45)].sum() / (seg * np.sum(hann ** 2))))
    alpha = p[(f >= 8) & (f <= 13)].mean()
    old = bool(p[(f >= 30) & (f <= 45)].mean() >= 0.25 * max(alpha, 1e-30))
    return rms, old


def candidates(rel):
    x, ch, fs = load(rel)
    q = quality_map(x, ch, fs)
    m = np.frombuffer(base64.b64decode(q["map"]), np.uint8).reshape(len(q["channels"]), q["n_bins"])
    idx = {canonical(c): i for i, c in reversed(list(enumerate(ch)))}
    n = int(WIN_S * fs)
    out = []
    for t in range(0, x.shape[1] // n):
        b = min(q["n_bins"] - 1, int((t + 0.5) * WIN_S / q["bin_s"]))
        for ci, name in enumerate(q["channels"]):
            if CODES[m[ci, b]] not in ("ok", "hf"):
                continue
            w = x[idx[name], t * n:(t + 1) * n]
            if not np.isfinite(w).all() or not 1.0 < np.ptp(w) <= q["art_thr_uv"]:
                continue
            rms, old = band_rms(w, fs)
            out.append({"record": rel, "channel": name, "t0": t * WIN_S, "rms": round(rms, 3), "old_rule": old, "f0": q["f0"]})
    return out


def neighbours(names, target):
    """Target plus up to 4 channels of the same side (or midline), in display order."""
    def side(c):
        return 0 if c.endswith("z") else int(c[-1]) % 2 + 1
    same = [c for c in names if side(c) == side(target) or side(c) == 0]
    i = same.index(target)
    lo = max(0, min(i - 2, len(same) - 5))
    return same[lo:lo + 5]


def render(rel, items):
    x, ch, fs = load(rel)
    idx = {canonical(c): i for i, c in reversed(list(enumerate(ch)))}
    names = quality_map(x, ch, fs)["channels"]
    band = butter(4, [1, 70], "band", fs=fs, output="sos")
    for it in items:
        sel = neighbours(names, it["channel"])
        a = int(it["t0"] * fs)
        lo, hi = max(0, a - int(2 * fs)), min(x.shape[1], a + int((WIN_S + 2) * fs))
        rows = []
        for c in sel:
            w = np.nan_to_num(x[idx[c], lo:hi])
            w = sosfiltfilt(band, w)
            f0 = it["f0"] or (60.0 if rel.startswith("chbmit") else 50.0)
            w = sosfiltfilt(tf2sos(*iirnotch(f0, 30, fs)), w)
            w = w[a - lo:a - lo + int(WIN_S * fs)]
            if fs != OUT_FS:
                w = resample_poly(w, OUT_FS, int(fs))
            rows.append(w)
        rows = np.stack(rows)
        half = float(np.clip(np.percentile(np.abs(rows), 99), 30, 600))    # one common scale per item
        it["view"] = {"ch": sel, "target": it["channel"], "half": round(half),
                      "x": [base64.b64encode(np.clip(np.round(r * 10), -32000, 32000).astype("<i2").tobytes()).decode() for r in rows]}


def main(out_html: str):
    rng = np.random.default_rng(SEED)
    cands = []
    for rel in RECORDS:
        c = candidates(rel)
        cands += c
        print(rel, len(c), flush=True)
    share, chosen = [], []
    for s, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        pool = [c for c in cands if lo <= c["rms"] < hi]
        share.append(len(pool) / len(cands))
        by = {}
        for i in rng.permutation(len(pool)):
            by.setdefault(pool[i]["record"], []).append(pool[i])
        take = []
        while len(take) < PER_STRATUM and any(by.values()):        # round-robin over records
            for r in list(by):
                if by[r] and len(take) < PER_STRATUM:
                    take.append(by[r].pop())
        chosen += [{**c, "stratum": s} for c in take]
    reps = [{**chosen[i], "repeat_of": int(i)} for i in rng.choice(len(chosen), REPEATS, replace=False)]
    allitems = chosen + reps
    order = rng.permutation(len(allitems))
    ids = {int(j): f"w{k:03d}" for k, j in enumerate(order)}
    for j, it in enumerate(allitems):
        it["id"] = ids[j]
    for it in allitems:
        if "repeat_of" in it:
            it["repeat_of"] = ids[it["repeat_of"]]
    for rel in RECORDS:
        render(rel, [it for it in allitems if it["record"] == rel])
    allitems.sort(key=lambda it: it["id"])
    pack = "hf149"
    html = (ROOT / "scripts/annotation149.html").read_text(encoding="utf-8")
    data = {"pack": pack, "items": [{"id": it["id"], **it["view"]} for it in allitems]}
    Path(out_html).write_text(html.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
    key = {"pack": pack, "stratum_edges_uv": EDGES[:-1], "stratum_share": [round(v, 5) for v in share], "n_eligible": len(cands),
           "items": [{k: v for k, v in it.items() if k not in ("view", "f0")} for it in allitems]}
    (ROOT / "docs/annotation149_key.json").write_text(json.dumps(key, indent=0), encoding="utf-8")
    print("items", len(allitems), "eligible", len(cands), "share", key["stratum_share"])


if __name__ == "__main__":
    main(sys.argv[1])
