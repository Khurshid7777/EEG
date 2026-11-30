"""Increment 100 (pre-registered: docs/preregistration_increment100.md): 64-electrode Laplacian vs edge effects, ds003775.

    PYTHONPATH=src python scripts/run_laplacian64_prereg100.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src python scripts/run_laplacian64_prereg100.py assess OUT.jsonl OUT.json
"""
import glob
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_laplacian_prereg99 import LOBES, MIN_CLEAN, boot  # noqa: E402


def cells(sig, spatial, geometry=None):
    from neurolens.layer3_features.regional import REGIONS, regional_series
    ser = regional_series(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, win_s=4.0, spatial=spatial, geometry=geometry)
    names = ser["channels"]
    A = np.asarray(ser["log10_abs"]["alpha"], float).copy()
    for ch, bad in ser.get("bad_windows_by_channel", {}).items():
        if ch in names and bad:
            A[names.index(ch), list(bad)] = np.nan
    ok = np.array([not a for a in ser["artefact"]])
    keys, X = [], []
    for lobe in LOBES:
        for side, odd in (("L", 1), ("R", 0)):
            idx = [names.index(c) for c in REGIONS[lobe] if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
            if idx:
                keys.append((lobe, side)); X.append(np.nanmean(A[idx], axis=0))
    return keys, np.array(X), ok


def one(path):
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer3_features.laplacian import load_template_xyz
    try:
        sig = ingest(path)
        geom = (list(sig.channel_names), load_template_xyz())
        res = {t: cells(sig, sp, g) for t, (sp, g) in {"car": ("car", None), "csd19": ("laplacian", None), "csd64": ("laplacian", geom)}.items()}
        keep = np.ones(res["car"][1].shape[1], bool)
        for k, X, ok in res.values():
            keep &= ok & np.isfinite(X).all(axis=0)
        if keep.sum() < MIN_CLEAN:
            return {"file": Path(path).name, "excluded": f"clean_windows<{MIN_CLEAN}:{int(keep.sum())}"}
        out = {"file": Path(path).name, "n_clean": int(keep.sum())}
        for t, (keys, X, _) in res.items():
            Xk = X[:, keep]
            ev = np.linalg.eigvalsh(np.cov(Xk))[::-1]
            top = keys[int(np.argmax(Xk.mean(axis=1)))]
            out[t] = {"pc1": float(ev[0] / ev.sum()), "top": f"{top[0]}_{top[1]}"}
        return out
    except Exception as exc:  # noqa: BLE001
        return {"file": Path(path).name, "excluded": "error:" + repr(exc)[:100]}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        used = {json.loads(l)["file"] for l in open("docs/increment99_ds003775.jsonl") if "excluded" not in json.loads(l)}
        files = [f for f in sorted(glob.glob("data/openneuro/ds003775/*/ses-t1/eeg/*resteyesc*.edf")) if Path(f).name in used]
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(w) as ex, open(sys.argv[2], "w") as fh:
            for r in ex.map(one, files):
                fh.write(json.dumps(r) + "\n"); fh.flush()
    else:
        from neurolens.evaluation.prereg import clopper_pearson
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        ok = [r for r in rows if "excluded" not in r]
        post = lambda r, t: int(r[t]["top"].split("_")[0] in ("occipital", "parietal"))  # noqa: E731
        k64 = sum(post(r, "csd64") for r in ok); k19 = sum(post(r, "csd19") for r in ok); kc = sum(post(r, "car") for r in ok)
        ci1 = [round(float(x), 3) for x in clopper_pearson(k64, len(ok))]
        d_pc = [r["csd64"]["pc1"] - r["car"]["pc1"] for r in ok]
        d_post = [post(r, "csd64") - post(r, "csd19") for r in ok]
        res = {"n_used": len(ok), "excluded": [r for r in rows if "excluded" in r],
               "H1": {"k": k64, "share": round(k64 / len(ok), 3), "ci95": ci1, "csd19_share": round(k19 / len(ok), 3), "car_share": round(kc / len(ok), 3),
                      "top_cells": dict(Counter(r["csd64"]["top"] for r in ok))},
               "H2": {"mean_pc1_car": round(float(np.mean([r["car"]["pc1"] for r in ok])), 3), "mean_pc1_csd64": round(float(np.mean([r["csd64"]["pc1"] for r in ok])), 3),
                      "mean_pc1_csd19": round(float(np.mean([r["csd19"]["pc1"] for r in ok])), 3), "mean_diff_csd64_minus_car": round(float(np.mean(d_pc)), 3), "ci95": boot(d_pc)},
               "H3": {"mean_diff_posterior_share_64_minus_19": round(float(np.mean(d_post)), 3), "ci95": boot(d_post)}}
        res["H1"]["confirmed"] = bool(res["H1"]["share"] >= 0.90 and ci1[0] >= 0.85)
        res["H2"]["confirmed"] = bool(res["H2"]["mean_diff_csd64_minus_car"] <= -0.20 and res["H2"]["ci95"][1] <= -0.15)
        res["H3"]["confirmed"] = bool(res["H3"]["mean_diff_posterior_share_64_minus_19"] >= 0.10 and res["H3"]["ci95"][0] > 0)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False, indent=1))
