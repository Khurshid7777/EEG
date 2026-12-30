"""Increment 191: epoch features for training and testing the monitor's model.

    python scripts/monitor_training_data.py OUT_DIR train     CHB-MIT (files with seizures, 22 patients), Siena (9 patients), 150 normal NMT records
    python scripts/monitor_training_data.py OUT_DIR test      Siena PN01 PN03 PN06 PN10 PN14, chb06
A file that this script downloaded is deleted after its features are saved; files that were there stay.
"""
import json
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
CACHE, PIECE, EDGE = ROOT / "data/physionet", 600, 15
SIENA = ("PN00", "PN05", "PN07", "PN09", "PN11", "PN12", "PN13", "PN16", "PN17")


def piece(job):
    import pyedflib

    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.layer1_ingest.electrodes import is_eeg_channel, normalize_channel_name
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer2_preprocess.reref import rereference
    from neurolens.layer3_features.epoch_fast import epoch_arrays
    from neurolens.pipeline.config_loader import load_configs

    path, a, b, total, small = job          # small: as the NMT records are, 19 electrodes at 200 Hz
    lo, hi = max(0, a - EDGE), min(total, b + EDGE)
    with pyedflib.EdfReader(path) as r:
        names, data, fs = [], [], None
        for i in range(r.signals_in_file):
            n = normalize_channel_name(r.getLabel(i))
            f = int(round(r.getSampleFrequency(i)))
            if is_eeg_channel(n) and n not in names and f == (fs or f):
                fs = f
                names.append(n)
                data.append(r.readSignal(i, lo * fs, (hi - lo) * fs))
    if small:
        from math import gcd

        from scipy.signal import resample_poly

        from neurolens.layer1_ingest.file_check import STANDARD_1020

        idx = [i for i, n in enumerate(names) if n in STANDARD_1020]
        names, g = [names[i] for i in idx], gcd(200, fs)
        data, fs = resample_poly(np.array(data)[idx], 200 // g, fs // g, axis=1), 200
    s = rereference(apply_filters(UnifiedSignal(signal=np.array(data, dtype=np.float32), sampling_rate_hz=fs, channel_names=names, reference="original"), load_configs().filters), "average")
    d = epoch_arrays(s.signal, fs)
    keep = slice(a - lo, a - lo + (b - a))
    return names, {k: v[keep].astype(np.float32) for k, v in d.items() if k != "epoch_relpow"}, {k: v[keep].astype(np.float32) for k, v in d["epoch_relpow"].items()}


def save(pool, path, seizures, subject, dst, small=False):
    import pyedflib

    with pyedflib.EdfReader(str(path)) as r:
        total = int(r.getFileDuration())
    if total < 200:
        print("short, left out:", path.name, total, flush=True)
        return
    got = list(pool.map(piece, [(str(path), a, min(a + PIECE, total), total, small) for a in range(0, total, PIECE) if total - a > 60]))
    d = {k: np.vstack([g[1][k] for g in got]) for k in got[0][1]}
    d["epoch_relpow"] = {k: np.vstack([g[2][k] for g in got]) for k in got[0][2]}
    d.update(names=got[0][0], file=path.name, subject=subject, seizures=seizures, total=len(d["epoch_rms"]))
    dst.write_bytes(pickle.dumps(d))


def nmt_ids(used):
    x = sorted(p for p in (ROOT / "data/nmt/normal").glob("*.edf") if p.stem not in used)
    random.Random(191).shuffle(x)
    return x[:150]


def main(out, what, used=None):
    from neurolens.datasets.physionet import client_for

    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if what == "train":
        c = client_for("chbmit", CACHE)
        for i in range(1, 25):
            if i not in (6, 21):
                jobs += [(c, a) for a in c.annotations(f"chb{i:02d}") if a.seizures and "+" not in a.file]
        s = client_for("siena", CACHE)
        jobs += [(s, a) for q in SIENA for a in s.annotations(q)]
    jobs = [j for j in jobs if not (out / (Path(j[1].file).stem + ".pkl")).exists()]

    def get(j):
        had = j[0].is_cached(j[1].file)
        try:
            return had, j[0].fetch(j[1].file)
        except Exception as e:  # noqa: BLE001
            return had, e
    with ProcessPoolExecutor(4) as pool:
        if what == "test":
            from assess_alarm_reference import seizures

            truth = {}
            for f, a, b in seizures():
                truth.setdefault(f, []).append((a, b))
            for f in sorted(p for q in ("PN01", "PN03", "PN06", "PN10", "PN14", "chb06") for p in CACHE.rglob(q + "*.edf")):
                if not (out / (f.stem + ".pkl")).exists():
                    save(pool, f, truth.get(f, []), f.name[:5] if "chb" in f.name else f.name[:4], out / (f.stem + ".pkl"))
                    print(f.name, flush=True)
                if "PN" in f.name and not (out.parent / "test19" / (f.stem + ".pkl")).exists():
                    (out.parent / "test19").mkdir(exist_ok=True)
                    save(pool, f, truth.get(f, []), f.name[:4], out.parent / "test19" / (f.stem + ".pkl"), small=True)
            return
        for p in nmt_ids(set(json.loads(Path(used).read_text()))):
            if not (out / f"nmt_{p.stem}.pkl").exists():
                save(pool, p, [], "nmt", out / f"nmt_{p.stem}.pkl")
        print("nmt done", flush=True)
        with ThreadPoolExecutor(3) as net:                       # three files ahead at most: the disk is small
            waiting = [(j, net.submit(get, j)) for j in jobs[:3]]
            rest = iter(jobs[3:])
            while waiting:
                (c, a), fut = waiting.pop(0)
                had, f = fut.result()
                if isinstance(f, Exception):
                    print("failed", a.file, repr(f)[:120], flush=True)
                else:
                    try:
                        save(pool, f, [(z.onset_s, z.offset_s) for z in a.seizures], a.subject, out / (f.stem + ".pkl"))
                        print(a.file, len(a.seizures), flush=True)
                    except Exception as e:  # noqa: BLE001
                        print("failed", a.file, repr(e)[:120], flush=True)
                    if not had:
                        f.unlink()
                if nxt := next(rest, None):
                    waiting.append((nxt, net.submit(get, nxt)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *sys.argv[3:])
