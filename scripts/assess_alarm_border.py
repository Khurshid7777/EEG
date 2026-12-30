"""Increment 185: how the seizure probability moves when the beginning of a record is cut off, on records not seen before.

    python scripts/assess_alarm_border.py SEEN.json OUT.jsonl [SEED [OTHER.jsonl]]     (records of OTHER are left out too)
"""
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
RED, NEAR, CUTS = 0.8, 0.75, (0, 10, 30, 60)


def highest(f, a, how="А"):
    from neurolens.layer4_detect import ml_ictal as M

    from assess_alarm_reference import REFERENCE

    model = M.load_model(str(ROOT / "configs/models/ictal_gbm_offline_v2.json"))
    g = SimpleNamespace(epoch_rms=np.asarray(f.epoch_rms)[a:], epoch_band_conc=np.asarray(f.epoch_band_conc)[a:], epoch_domfreq=np.asarray(f.epoch_domfreq)[a:],
                        epoch_relpow={k: np.asarray(v)[a:] for k, v in f.epoch_relpow.items()})
    plain = M.causal_baseline
    M.causal_baseline = lambda x, init=None: plain(x, init=REFERENCE[how](x) if init is None else init)
    try:
        return max([q for _, _, q in M.probability_runs(model.predict_proba(M.featurize(g)), 0.3, 15)], default=0.0)
    finally:
        M.causal_baseline = plain


def one(item):
    from assess_bandwidth import load
    from neurolens.layer4_detect import ml_ictal as M
    from neurolens.pipeline import Pipeline

    got, old = {}, M.MLIctalDetector.detect

    def spy(self, sig, features, *a, **k):
        got["f"] = features
        return old(self, sig, features, *a, **k)
    M.MLIctalDetector.detect = spy
    r = Pipeline(provider_pref="deterministic").analyze_signal(load(item)).result_json
    M.MLIctalDetector.detect = old
    return {**item, "red": any(c["code"] == "seizure_candidate" for c in r["critical_findings"]), "p": [highest(got["f"], a) for a in CUTS], "g": [highest(got["f"], a, "Г") for a in CUTS]}


def main(seen: Path, out: Path, seed: int = 185, other: Path | None = None):
    import pyedflib

    old = {i["id"] for i in json.loads(seen.read_text())}
    if other:
        old |= {json.loads(x)["id"] for x in other.read_text().splitlines()}
    items = []
    for kind in ("normal", "abnormal"):
        files = [p for p in sorted((ROOT / "data/nmt" / kind).glob("*.edf")) if p.stem not in old]
        random.Random(seed).shuffle(files)
        n = 0
        for p in files:
            with pyedflib.EdfReader(str(p)) as r:
                if r.getFileDuration() < 360:
                    continue
            items.append({"id": p.stem, "set": "nmt_" + kind, "age": None, "path": str(p.relative_to(ROOT))})
            n += 1
            if n == 60:
                break
    done = {json.loads(x)["id"] for x in out.read_text().splitlines()} if out.exists() else set()
    with ProcessPoolExecutor(4) as pool, open(out, "a") as fh:
        for r in pool.map(one, [i for i in items if i["id"] not in done]):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    report(out)


def report(out: Path):
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert all(r["red"] == (r["p"][0] >= RED) for r in rows), "the script and the program disagree"
    appear = [r for r in rows if r["p"][0] < RED and max(r["p"][1:]) >= RED]
    near = [r for r in appear if r["p"][0] >= NEAR]
    print(f"P1: red appears without the beginning in {len(appear)} records, near the border on the whole record {len(near)}")
    for s in ("nmt_normal", "nmt_abnormal"):
        x = [r for r in rows if r["set"] == s]
        quiet = [r for r in x if r["p"][0] < RED]
        print(f"{s}: {len(x)} records, red {len(x) - len(quiet)}, note {sum(r['p'][0] >= NEAR for r in quiet)} of {len(quiet)} without red; red lost in {sum(r['p'][0] >= RED and min(r['p'][1:]) < RED for r in x)}, appears in {sum(r in appear for r in x)}")
    for key, name in (("p", "now"), ("g", "quieter reference")):
        for s in ("nmt_normal", "nmt_abnormal"):
            v = [r[key] for r in rows if r["set"] == s and key in r]
            if v:
                print(f"{name}, {s}: red {sum(a[0] >= RED for a in v)} of {len(v)}; changes when the beginning is cut {sum(any((b >= RED) != (a[0] >= RED) for b in a) for a in v)}")
    print("appearing:", sorted(round(r["p"][0], 2) for r in appear))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 185, Path(sys.argv[4]) if len(sys.argv) > 4 else None) if len(sys.argv) > 2 else report(Path(sys.argv[1]))
