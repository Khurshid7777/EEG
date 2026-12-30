"""Increment 190: epoch features of whole long recordings, piece by piece, as the monitor's detector needs them.

    python scripts/monitor_features.py OUT_DIR NAME_PART [NAME_PART ...]        (parts of file names in data/physionet)
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
PIECE, EDGE = 600, 15          # s; every piece is read with a margin, so that filters have no edge inside


def piece(job):
    import pyedflib

    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.layer1_ingest.electrodes import is_eeg_channel, normalize_channel_name
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer2_preprocess.reref import rereference
    from neurolens.layer3_features.feature_set import compute_features
    from neurolens.pipeline.config_loader import load_configs

    path, a, b, total = job
    lo, hi = max(0, a - EDGE), min(total, b + EDGE)
    with pyedflib.EdfReader(path) as r:
        fs, names, data = int(round(r.getSampleFrequency(0))), [], []
        for i in range(r.signals_in_file):
            n = normalize_channel_name(r.getLabel(i))
            if is_eeg_channel(n) and n not in names and int(round(r.getSampleFrequency(i))) == fs:
                names.append(n)
                x = r.readSignal(i, lo * fs, (hi - lo) * fs)
                data.append(x * (1000 if r.getPhysicalDimension(i).strip().lower() == "mv" else 1))
    cfg = load_configs().filters
    f = compute_features(rereference(apply_filters(UnifiedSignal(signal=np.array(data, dtype=np.float32), sampling_rate_hz=fs, channel_names=names, reference="original"), cfg), "average"), cfg)
    keep = slice(a - lo, a - lo + (b - a))
    return names, {k: np.asarray(getattr(f, k), float)[keep] for k in ("epoch_rms", "epoch_band_conc", "epoch_domfreq")}, {k: np.asarray(v, float)[keep] for k, v in f.epoch_relpow.items()}


def main(out, parts):
    import pyedflib

    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for f in sorted(p for p in (ROOT / "data/physionet").rglob("*.edf") if any(q in p.name for q in parts)):
            dst = out / (f.stem + ".pkl")
            if dst.exists():
                continue
            with pyedflib.EdfReader(str(f)) as r:
                total = int(r.getFileDuration())
            got = list(pool.map(piece, [(str(f), a, min(a + PIECE, total), total) for a in range(0, total, PIECE)]))
            d = {k: np.vstack([g[1][k] for g in got]) for k in got[0][1]}
            d["epoch_relpow"] = {k: np.vstack([g[2][k] for g in got]) for k in got[0][2]}
            d.update(names=got[0][0], file=f.name, total=total)
            dst.write_bytes(pickle.dumps(d))
            print(f.name, total, d["epoch_rms"].shape, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
