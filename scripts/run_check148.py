"""Increment 148 (docs/preregistration_increment148.md): absolute hf rule; real-data check."""
from __future__ import annotations

import base64
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from neurolens.layer1_ingest.registry import ingest  # noqa: E402
from neurolens.layer3_features.regional import canonical  # noqa: E402
from neurolens.outputs.quality import CODES, quality_map  # noqa: E402

OLD_REV = "41832c7"            # increment 147 implementation (ratio-to-alpha rule)
CONFIRM = ["chbmit/chb01/chb01_01.edf", "chbmit/chb02/chb02_01.edf", "chbmit/chb03/chb03_01.edf", "chbmit/chb05/chb05_01.edf",
           "chbmit/chb08/chb08_02.edf", "siena/PN01/PN01-1.edf", "siena/PN03/PN03-1.edf", "siena/PN03/PN03-2.edf"]
MAX_S, INJ_RMS = 3600, 8.0


def old_quality():
    src = subprocess.run(["git", "show", f"{OLD_REV}:src/neurolens/outputs/quality.py"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    spec = importlib.util.spec_from_loader("neurolens.outputs.quality_old", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "neurolens.outputs"
    exec(compile(src, "quality_old", "exec"), mod.__dict__)  # noqa: S102 - our own committed code
    return mod.quality_map


def records():
    import run_check147 as R147

    out = [("confirm", n, ROOT / "data/physionet" / n) for n in CONFIRM]
    out += [("seen", f"{db}/{n}", p) for db, n, p in R147.records()]
    return out


def decode(q):
    return np.frombuffer(base64.b64decode(q["map"]), np.uint8).reshape(len(q["channels"]), q["n_bins"])


def proxy_rms(x, rows, fs, q):
    """65-95 Hz RMS (uV) per channel x bin over non-artefact 2-s segments (band not used by the detector)."""
    seg = int(2 * fs)
    n, nb = x.shape[1], q["n_bins"]
    edges = np.linspace(0, n, nb + 1).astype(int)
    f = np.fft.rfftfreq(seg, 1 / fs)
    band = (f >= 65) & (f <= 95)
    hann = np.hanning(seg)
    out = np.full((len(rows), nb), np.nan)
    for b in range(nb):
        raw = np.nan_to_num(np.asarray(x[rows, edges[b]:edges[b + 1]], float))
        if raw.shape[1] < seg:
            continue
        sw = sliding_window_view(raw, seg, axis=1)[:, :: seg // 2, :]
        for c in range(len(rows)):
            s = sw[c][np.ptp(sw[c], axis=1) <= q["art_thr_uv"]]
            if len(s):
                p = (np.abs(np.fft.rfft((s - s.mean(axis=1, keepdims=True)) * hann, axis=1)) ** 2).mean(axis=0)
                out[c, b] = np.sqrt(2 * p[band].sum() / (seg * np.sum(hann ** 2)))
    return out


def one(kind, name, path, qold):
    s = ingest(path)
    x = np.asarray(s.signal, float)
    ch, fs = list(s.channel_names), float(s.sampling_rate_hz)
    if kind == "confirm":
        x = x[:, : int(MAX_S * fs)].copy()
    del s
    res = {"kind": kind, "record": name, "fs": fs, "dur_s": x.shape[1] / fs}
    qn, qo = quality_map(x, ch, fs), qold(x, ch, fs)
    mn, mo = decode(qn), decode(qo)
    hf, ok = CODES.index("hf"), 0
    res["hf_new"], res["hf_old"] = float(np.mean(mn == hf)), float(np.mean(mo == hf))
    other = ~(np.isin(mn, [ok, hf]) & np.isin(mo, [ok, hf]))
    res["other_cells_identical"] = bool((mn[other] == mo[other]).all())
    res["ok_new"], res["ok_old"] = float(np.mean(mn == ok)), float(np.mean(mo == ok))
    if kind != "confirm":
        return res
    idx = {canonical(c): i for i, c in reversed(list(enumerate(ch)))}
    names = qn["channels"]
    if fs >= 200:
        rms = proxy_rms(x, [idx[c] for c in names], fs, qn)
        for label, m in (("new", mn), ("old", mo)):
            a, b = rms[(m == hf) & np.isfinite(rms)], rms[(m == ok) & np.isfinite(rms)]
            res[f"proxy_{label}"] = {"n_hf": int(a.size), "n_ok": int(b.size),
                                     "ratio": float(np.median(a) / np.median(b)) if a.size and b.size else None}
    # injection: 3 spans of 100 s, one per third of the record, random channel, 30-45 Hz noise of INJ_RMS uV
    rng = np.random.default_rng(148)
    dur, bs = x.shape[1] / fs, qn["bin_s"]
    y = x.copy()
    inj = []
    for k in range(3):
        c = str(rng.choice(names))
        t0 = k * dur / 3 + float(rng.uniform(0, max(0.0, dur / 3 - 100)))
        a, b = int(t0 * fs), int((t0 + 100) * fs)
        z = sosfiltfilt(butter(4, [30, 45], "band", fs=fs, output="sos"), rng.standard_normal(b - a))
        y[idx[c], a:b] += z * INJ_RMS / z.std()
        inj.append((c, t0))
    for label, q2, base in (("new", quality_map(y, ch, fs), mn), ("old", qold(y, ch, fs), mo)):
        m2 = decode(q2)
        cells = hit = 0
        for c, t0 in inj:
            ci = names.index(c)
            span = np.arange(int(np.ceil(t0 / bs)), int(np.floor((t0 + 100) / bs)))
            elig = np.isin(base[ci, span], [ok, hf]) if label == "new" else np.isin(base[ci, span], [ok, hf])
            cells += int(elig.sum())
            hit += int(((m2[ci, span] == hf) & elig).sum())
        res[f"inject_{label}"] = {"cells": cells, "hit": hit}
    return res


def main():
    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    qold = old_quality()
    out = []
    for kind, name, p in records():
        cp = cache / (name.replace("/", "_") + ".json")
        if cp.exists():
            out.append(json.loads(cp.read_text()))
            continue
        try:
            r = one(kind, name, p, qold) if p.exists() else {"kind": kind, "record": name, "error": "not available"}
        except Exception as exc:  # noqa: BLE001
            r = {"kind": kind, "record": name, "error": repr(exc)}
        cp.write_text(json.dumps(r))
        out.append(r)
        print(name, "done", r.get("error", ""), flush=True)
    (ROOT / "docs/increment148_analysis.json").write_text(json.dumps(out, indent=1))
    print("wrote")


if __name__ == "__main__":
    main()
