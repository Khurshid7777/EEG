"""Increment 190: what the seizure alarms of the monitor stand on (docs/increment190_report.md).

    python scripts/assess_false_alarms.py FEATURES_DIR OUT.jsonl        alarms of whole recordings with measures of the signal around each
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
FRONT = ("Fp1", "Fp2", "F7", "F8", "F9", "F10")


def raw(path, a, b):
    """19 standard electrodes (those present), microvolts, common average reference; names, fs, data."""
    import pyedflib
    from scipy.signal import butter, iirnotch, filtfilt, sosfiltfilt

    from neurolens.layer1_ingest.electrodes import normalize_channel_name
    from neurolens.layer1_ingest.file_check import STANDARD_1020

    with pyedflib.EdfReader(str(path)) as r:
        fs, names, data = int(round(r.getSampleFrequency(0))), [], []
        a = max(0, int(a))
        for i in range(r.signals_in_file):
            n = normalize_channel_name(r.getLabel(i))
            if n in STANDARD_1020 and n not in names:
                names.append(n)
                data.append(r.readSignal(i, a * fs, int(b - a) * fs))
    x = np.array(data)
    x = sosfiltfilt(butter(2, [0.5, 70], "bandpass", fs=fs, output="sos"), x - x.mean(1, keepdims=True), axis=1)
    return names, fs, filtfilt(*iirnotch(50, 20, fs), x, axis=1)


def measures(names, fs, x):
    """What a reader looks at: muscle, eyes, one bad electrode, and whether the waves repeat regularly away from the forehead."""
    med = np.median(np.std(x, axis=1))
    worst = float(np.max(np.std(x, axis=1)) / med)
    good = [i for i in range(len(names)) if np.std(x[i]) < 4 * med]
    y = x[good] - np.median(x[good], axis=0)
    names = [names[i] for i in good]
    f, p = np.fft.rfftfreq(y.shape[1], 1 / fs), np.abs(np.fft.rfft(y * np.hanning(y.shape[1]), axis=1)) ** 2
    band = lambda lo, hi: p[:, (f >= lo) & (f < hi)].sum(1)  # noqa: E731
    front = np.array([n in FRONT for n in names])
    muscle = float(np.median(band(30, 70) / band(1, 70)))
    eyes = float(np.sqrt(np.median(band(0.5, 4)[front]) / np.median(band(0.5, 4)[~front]))) if front.any() else float("nan")
    # regularity: the highest repeat (0.12-1 s) of the 1-20 Hz waves in 4-s pieces, median over the electrodes behind the forehead
    q = np.fft.irfft(np.fft.rfft(y[~front], axis=1) * ((f >= 1) & (f <= 20)), n=y.shape[1], axis=1)
    n, best = 4 * fs, []
    for a in range(0, q.shape[1] - n + 1, fs):
        z = q[:, a:a + n] - q[:, a:a + n].mean(1, keepdims=True)
        ac = np.fft.irfft(np.abs(np.fft.rfft(z, 2 * n, axis=1)) ** 2, axis=1)[:, :n]
        ac = ac / ac[:, :1] * n / (n - np.arange(n))
        lo, hi = int(.12 * fs), fs
        s = ac[:, lo:hi]
        peak = np.where((s[:, 1:-1] > s[:, :-2]) & (s[:, 1:-1] > s[:, 2:]), s[:, 1:-1], 0).max(1)
        best.append(float(np.median(peak)))
    return {"muscle": round(muscle, 4), "eyes": round(eyes, 2), "worst": round(worst, 1), "rhythm": round(max(best), 3)}


def one(job):
    path, t, kind = job
    names, fs, x = raw(path, t - 30, t)
    return {"file": path.name, "t": t, "kind": kind, **measures(names, fs, x)}


def main(feats, out):
    from assess_alarm_reference import seizures
    from assess_loud_monitor import alarms

    where, truth = {p.name: p for p in (ROOT / "data/physionet").rglob("*.edf")}, {}
    for f, a, b in seizures():
        truth.setdefault(f.name, []).append((a, b))
    jobs, hours = [], {}
    for p in sorted(feats.glob("*.pkl")):
        d = pickle.load(open(p, "rb"))
        hours[d["file"]] = d["total"] / 3600
        last = -1e9
        for t in alarms(d, True):
            sz = [(a, b) for a, b in truth.get(d["file"], []) if a - 30 <= t <= b + 60]
            if t - last > 95:                                  # reminders of one alarm are one episode
                jobs.append((where[d["file"]], t, "seizure" if sz else "other"))
            last = t
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs))
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for who in sorted({f[:4] for f in hours}):
        h, r = sum(v for k, v in hours.items() if k[:4] == who), [q for q in rows if q["file"][:4] == who]
        print(f"{who}: {h:.1f} h, episodes in seizures {sum(q['kind'] == 'seizure' for q in r)} of {sum(len(v) for k, v in truth.items() if k[:4] == who)}, others {sum(q['kind'] == 'other' for q in r)} = {sum(q['kind'] == 'other' for q in r) / h:.2f}/h")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
