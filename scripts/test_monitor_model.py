"""Increment 191: the registered comparison of the present and the new model of the monitor (docs/preregistration_increment191.md).

    python scripts/test_monitor_model.py normals OUT_DIR LIST.json       features of normal records ([{id, set, path}])
    python scripts/test_monitor_model.py run NEW.json TEST_DIR TEST19_DIR NORMALS_DIR
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
LEVEL, LOUD = 0.7, 1.3
OLD = ROOT / "configs/models/ictal_gbm_realtime_v2.json"


def both(d, new, a=0, b=None, gain=1.0):
    """Smoothed probabilities (present model, new model) of one stream."""
    from neurolens.layer4_detect import ml_ictal as M
    from train_monitor_model import smooth

    q = slice(a, b)
    rms = d["epoch_rms"][q].astype(float).copy()
    rms[:25] *= gain
    rest = (d["epoch_band_conc"][q], d["epoch_domfreq"][q], {k: v[q] for k, v in d["epoch_relpow"].items()})
    X = np.vstack([p for p in [M.StreamingFeaturizer(LOUD).push(rms, *rest)]])
    Y = M.StreamingFeaturizerV6(LOUD).push(rms, *rest, d["epoch_rho"][q])
    return smooth(M.load_model(OLD).predict_proba(X)), smooth(M.load_model(new).predict_proba(Y))


def whole(job):
    path, new = job
    d = pickle.load(open(path, "rb"))
    return d["file"], d["seizures"], both(d, new)


def loud(job):
    path, new = job
    d, out = pickle.load(open(path, "rb")), []
    for s, e in d["seizures"]:
        for lead in (120, 480):
            a = int(s) - lead
            if a >= 0:
                out.append((d["file"], [(lead, lead + e - s)], both(d, new, a, a + 1200, 3.0)))
    return out


def run(new, test, test19, normals):
    from train_monitor_model import events

    def go(fn, folder):
        with ProcessPoolExecutor(4) as pool:
            return list(pool.map(fn, [(p, new) for p in sorted(Path(folder).glob("*.pkl"))]))

    def pair(rows):
        return [events([(f, s, p[i]) for f, s, p in rows], LEVEL) for i in (0, 1)]

    def tell(name, r):
        print(f"{name}: found {r[0]['found']} -> {r[1]['found']} of {r[0]['n']}, delay {r[0]['late']:.0f} -> {r[1]['late']:.0f} s, others {r[0]['rate']:.2f} -> {r[1]['rate']:.2f}/h ({r[0]['other']} -> {r[1]['other']} in {r[0]['h']:.1f} h)")
        return r
    T = go(whole, test)
    for who in sorted({f[:4] for f, _, _ in T}):
        tell("  " + who, pair([r for r in T if r[0][:4] == who]))
    t = tell("six patients", pair(T))
    N = go(whole, normals)
    oslo, nmt = (tell(n, pair([r for r in N if (r[0].startswith("sub")) == o])) for n, o in (("Oslo", True), ("NMT normals", False)))
    small = tell("Siena as 19 electrodes, 200 Hz", pair(go(whole, test19)))
    siena = pair([r for r in T if r[0].startswith("PN")])
    noisy = tell("loud beginning", pair([r for rows in go(loud, test) for r in rows]))
    ok = {"T1": t[1]["found"] >= t[0]["found"] - 1, "T2": t[1]["rate"] <= .9 * t[0]["rate"], "T3": oslo[1]["rate"] <= .5 * oslo[0]["rate"], "T4": nmt[1]["rate"] <= .35 * nmt[0]["rate"],
          "T5": small[1]["found"] >= small[0]["found"] - 1 and small[1]["found"] >= siena[1]["found"] - 2, "T6": noisy[1]["found"] >= noisy[0]["found"] - 2}
    print("Siena full, new:", siena[1]["found"], "| conditions:", ok, "| ALL" if all(ok.values()) else "| NOT ALL")


def normals(out, listing):
    import pyedflib
    from monitor_training_data import save

    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for r in json.loads(Path(listing).read_text()):
            dst = out / f"{r['set']}_{r['id']}.pkl"
            if not dst.exists():
                src = ROOT / r["path"]
                try:
                    pyedflib.EdfReader(str(src)).close()
                except OSError:                                   # one Oslo record starts at "10.55.60"; pyedflib refuses it
                    raw, src = src.read_bytes(), out / src.name
                    src.write_bytes(raw[:176] + b"00.00.00" + raw[184:])
                save(pool, src, [], "normal", dst)
                if src.parent == out:
                    src.unlink()


if __name__ == "__main__":
    if sys.argv[1] == "normals":
        normals(Path(sys.argv[2]), sys.argv[3])
    else:
        run(*sys.argv[2:])
