"""Increment 186: the reference of amplitude used only when the beginning of a routine recording is loud.

    python scripts/assess_loud_start.py seizures CACHE_DIR SEIZURES.json     (list of [file, [[start, end], ...]] of CHB-MIT)
    python scripts/assess_loud_start.py routine SCREEN.json OUT.jsonl        (list of [id, kind, loudness of the raw signal])
"""
import json
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
LOUD, RED, GAINS, CUTS = 1.3, 0.8, (1, 1.5, 2, 3), (0, 10, 30, 60)


def runs(f, rule):
    from neurolens.layer4_detect import ml_ictal as M

    model = M.load_model(str(ROOT / "configs/models/ictal_gbm_offline_v2.json"))
    return M.probability_runs(model.predict_proba(M.featurize(f, loud_start=LOUD if rule else None)), 0.3, 15)


def judge(path):
    from assess_alarm_reference import take

    d = pickle.load(open(path, "rb"))
    from neurolens.layer4_detect.ml_ictal import MLDetectorConfig, MLIctalDetector, load_model

    real = MLIctalDetector(load_model(str(ROOT / "configs/models/ictal_gbm_offline_v2.json")), MLDetectorConfig(threshold=0.3, min_epochs=15, loud_start=LOUD))
    (a, b), every, out = d["sz"], np.arange(len(d["epoch_rms"])), {"file": d["file"], "lead": d["lead"], "start": path.stem}
    for g in GAINS:
        f = take(d, every)
        f.epoch_rms[:25] *= g
        out[g] = [max([q for x, y, q in runs(f, rule) if x <= b and y >= a], default=0.0) for rule in (False, True)]
        f.epoch_times, f.eeg_channels = every, [str(i) for i in range(f.epoch_rms.shape[1])]
        out[g].append(float(any(e.t_start <= b and e.t_end + 1 >= a for e in real.detect(None, f, None))))      # the program itself, rule E
    return out


def seizures(cache, listing):
    from assess_alarm_reference import LEADS, crop

    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(ROOT / "data/physionet/chbmit" / f, a, b, lead, cache / f"{Path(f).stem}_{int(a)}_{lead}.pkl")
            for f, sz in json.loads(listing.read_text()) for a, b in sz for lead in LEADS if a >= lead and (ROOT / "data/physionet/chbmit" / f).exists()]
    print(len(jobs), "pieces", flush=True)
    with ProcessPoolExecutor(4) as pool:
        for fut, j in [(pool.submit(crop, j), j) for j in jobs]:
            if fut.exception():
                print("failed:", j[0].name, repr(fut.exception())[:150], flush=True)
        rows = list(pool.map(judge, sorted(cache.glob("*.pkl"))))
    n = len(rows)
    print(n, "pieces,", len({r["file"][:5] for r in rows}), "patients")
    for g in GAINS:
        print(f"x{g}: found now {sum(r[g][0] > 0 for r in rows)}, new {sum(r[g][1] > 0 for r in rows)}; red now {sum(r[g][0] >= RED for r in rows)}, new {sum(r[g][1] >= RED for r in rows)}")
    now, new = (sum(r[g][i] > 0 for r in rows for g in GAINS[1:]) for i in (0, 1))
    print(f"P1: loud together {now} -> {new} of {3 * n}, {100 * (new - now) / (3 * n):+.1f} points (needs +10)")
    both = sum(r[g][2] > 0 for r in rows for g in GAINS[1:])
    print(f"E1 (old events kept, new ones added in yellow): {now} -> {both} of {3 * n}, {100 * (both - now) / (3 * n):+.1f} points (needs +10); by gain", {g: (sum(r[g][0] > 0 for r in rows), sum(r[g][2] > 0 for r in rows)) for g in GAINS})
    who = {p: sum((r[g][1] > 0) - (r[g][0] > 0) for r in rows if r["file"][:5] == p for g in GAINS[1:]) for p in sorted({r["file"][:5] for r in rows})}
    print("gain by patient:", who)


def one(item):
    from assess_alarm_reference import take
    from assess_bandwidth import load
    from neurolens.layer4_detect import ml_ictal as M
    from neurolens.pipeline import Pipeline

    got, old = {}, M.MLIctalDetector.detect

    def spy(self, sig, features, *a, **k):
        got["f"] = features
        return old(self, sig, features, *a, **k)
    M.MLIctalDetector.detect = spy
    Pipeline(provider_pref="deterministic").analyze_signal(load(item))
    M.MLIctalDetector.detect = old
    f = got["f"]
    d = {k: np.asarray(getattr(f, k), float) for k in ("epoch_rms", "epoch_band_conc", "epoch_domfreq")} | {"epoch_relpow": {k: np.asarray(v, float) for k, v in f.epoch_relpow.items()}}
    n = len(d["epoch_rms"])
    p = [[max([q for _, _, q in runs(take(d, np.arange(a, n)), rule)], default=0.0) for a in CUTS] for rule in (False, True)]
    return {"id": item["id"], "set": item["set"], "loud": M.loud_start_ratio(d["epoch_rms"]), "now": p[0], "new": p[1]}


def routine(screen, out):
    items = []
    for kind, limit in (("normal", 80), ("abnormal", 60)):
        x = sorted(i for i, k, r in json.loads(screen.read_text()) if k == kind and r >= 1.2)
        random.Random(187).shuffle(x)
        items += [{"id": i, "set": "nmt_" + kind, "age": None, "path": f"data/nmt/{kind}/{i}.edf"} for i in x[:limit]]
    done = {json.loads(x)["id"] for x in out.read_text().splitlines()} if out.exists() else set()
    with ProcessPoolExecutor(4) as pool, open(out, "a") as fh:
        for r in pool.map(one, [i for i in items if i["id"] not in done]):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    for s in ("nmt_normal", "nmt_abnormal"):
        v = [r for r in rows if r["set"] == s and r["loud"] >= LOUD]
        print(f"{s}: loud {len(v)} of {sum(r['set'] == s for r in rows)} screened")
        for k in ("now", "new"):
            print(f"   {k}: red {sum(r[k][0] >= RED for r in v)}, any candidate {sum(r[k][0] > 0 for r in v)}, changes when cut {sum(any((b >= RED) != (r[k][0] >= RED) for b in r[k]) for r in v)}")


if __name__ == "__main__":
    {"seizures": seizures, "routine": routine}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
