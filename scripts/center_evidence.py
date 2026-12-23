"""Does the EEG over a cortical centre change when healthy people use it? (docs/preregistration_center_evidence.md)

    python scripts/center_evidence.py run OUT.jsonl [--workers 4]
    python scripts/center_evidence.py assess OUT.jsonl docs/center_evidence.json
Resumable: one JSON line per person. Recordings are downloaded one at a time and not kept."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neurolens.layer3_features.regional import REGIONS, canonical  # noqa: E402

CHANNELS = [c for r in REGIONS.values() for c in r]
PAIRS = {"central": ("C3", "C4"), "frontal": ("F3", "F4"), "temporal": ("T3", "T4"), "parietal": ("P3", "P4"), "occipital": ("O1", "O2")}
MAX_PTP_UV = 150.0
MAX_RATIO = 3.0      # EEGMMIDB only, amendment A1
MIN_EPOCHS_PER_HAND, MIN_CLEAN_S, MIN_SOUNDS = 10, 20.0, 100
SHARE, CI_LOW, ALPHA = 0.70, 0.50, 0.05
MMI = "https://physionet.org/files/eegmmidb/1.0.0"
ODD = "https://s3.amazonaws.com/openneuro.org/ds003061"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def zone_means(per_channel: dict) -> dict:
    return {z: float(np.mean([per_channel[c] for c in cs])) for z, cs in REGIONS.items()}


def clean(epochs: np.ndarray) -> np.ndarray:
    """Which epochs (n, channels, samples; microvolts) stay within the amplitude limit on every channel."""
    return np.ptp(epochs, axis=2).max(axis=1) <= MAX_PTP_UV


def clean_relative(epochs: np.ndarray) -> np.ndarray:
    """Amendment A1: no channel exceeds MAX_RATIO times its own median range over this person's epochs."""
    if not len(epochs):
        return np.zeros(0, bool)
    r = np.ptp(epochs, axis=2)
    return (r <= MAX_RATIO * np.median(r, axis=0)).all(axis=1)


def _log_power(epochs, fs, lo, hi):
    """Mean over epochs of ln band power, per channel."""
    n = epochs.shape[2]
    x = epochs - epochs.mean(axis=2, keepdims=True)
    p = np.abs(np.fft.rfft(x * np.hanning(n), axis=2)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    band = p[:, :, (f >= lo) & (f <= hi)].mean(axis=2)
    if not (band > 0).all():
        raise ValueError("flat channel")
    return np.log(band).mean(axis=0)


def motor_subject(epochs, fs, hands, channels) -> dict:
    """(left - right electrode) of ln P(right hand) - ln P(left hand), 8-30 Hz. Expected below zero over C3/C4."""
    d = _log_power(epochs[hands == "right"], fs, 8, 30) - _log_power(epochs[hands == "left"], fs, 8, 30)
    i = {c: k for k, c in enumerate(channels)}
    return {z: float(d[i[a]] - d[i[b]]) for z, (a, b) in PAIRS.items()}


def visual_subject(open_, closed, fs, channels) -> dict:
    return zone_means(dict(zip(channels, _log_power(closed, fs, 8, 13) - _log_power(open_, fs, 8, 13))))


def auditory_subject(epochs, fs, t0, channels) -> dict:
    """t0: seconds from epoch start to the sound."""
    t = np.arange(epochs.shape[2]) / fs - t0
    erp = epochs.mean(axis=0)
    erp = erp - erp[:, t < 0].mean(axis=1, keepdims=True)
    return zone_means(dict(zip(channels, np.abs(erp[:, (t >= 0.08) & (t <= 0.12)].mean(axis=1)))))


def _verdict(ok: list, excluded: dict) -> dict:
    k, n = int(sum(ok)), len(ok)
    lo, hi = wilson(k, n)
    share = k / n if n else 0.0
    return {"n": n, "k": k, "share": round(share, 3), "ci": [round(lo, 3), round(hi, 3)],
            "passed": bool(n and share >= SHARE and lo > CI_LOW), "excluded": excluded}


def assess(rows: list[dict]) -> dict:
    from scipy.stats import wilcoxon

    out = {}
    for key, zone in (("movement", "central"), ("vision", "occipital"), ("hearing", "temporal")):
        rel = [r for r in rows if key in r]
        got = [r[key] for r in rel if r[key]]
        exc = {r["subject"]: r.get(f"{key}_why") for r in rel if not r[key]}
        ok = [g[zone] < 0 for g in got] if key == "movement" else [max(g, key=g.get) == zone and g[zone] > 0 for g in got]
        res = _verdict(ok, exc)
        if key == "movement" and got:
            others = [z for z in PAIRS if z != zone]
            p = {z: float(wilcoxon([g[zone] - g[z] for g in got], alternative="less").pvalue) for z in others}
            res["median_index"] = {z: round(float(np.median([g[z] for g in got])), 4) for z in PAIRS}
            worst, holm = 0.0, {}
            for rank, z in enumerate(sorted(p, key=p.get)):
                worst = max(worst, min(1.0, p[z] * (len(p) - rank)))
                holm[z] = worst
            res["pairs"] = {z: {"p_holm": holm[z], "larger_in_centre": holm[z] < ALPHA} for z in others}
            res["passed"] = bool(res["passed"] and all(v["larger_in_centre"] for v in res["pairs"].values()))
        elif got:
            res["strongest_zone"] = {z: sum(max(g, key=g.get) == z for g in got) for z in REGIONS}
        out[key] = res
    return out


def _fetch(url: str, path: Path) -> Path:
    subprocess.run(["curl", "-sSfL", "--retry", "5", "--max-time", "600", "-o", str(path), url], check=True, capture_output=True)
    return path


def _load(raw):
    """(19 channels x samples in microvolts, 1-40 Hz, average reference; fs)."""
    raw.load_data(verbose="error")
    names = {}
    for c in raw.ch_names:
        n = c.strip(".").upper().replace("FP", "Fp").replace("Z", "z")
        names.setdefault(canonical(n), c)
    x = raw.copy().pick([names[c] for c in CHANNELS]).reorder_channels([names[c] for c in CHANNELS])
    x.filter(1.0, 40.0, picks="all", verbose="error")
    d = x.get_data() * 1e6
    return d - d.mean(axis=0), float(raw.info["sfreq"])


def _cut(sig, fs, starts, dur):
    n = int(round(dur * fs))
    at = [int(round(s * fs)) for s in starts]
    at = [a for a in at if a >= 0 and a + n <= sig.shape[1]]
    return np.stack([sig[:, a:a + n] for a in at]) if at else np.empty((0, sig.shape[0], n))


def _mmi(s: str) -> dict:
    import mne

    row = {"subject": s, "kind": "eegmmidb", "movement": None, "vision": None}
    with tempfile.TemporaryDirectory() as d:
        def get(run):
            raw = mne.io.read_raw_edf(_fetch(f"{MMI}/{s}/{s}{run}.edf", Path(d) / f"{run}.edf"), verbose="error")
            if raw.info["sfreq"] != 160:
                raise ValueError(f"sampling rate {raw.info['sfreq']}")
            return raw
        try:
            ep, hands = [], []
            for run in ("R03", "R07", "R11"):
                raw = get(run)
                sig, fs = _load(raw)
                for code, hand in (("T1", "left"), ("T2", "right")):
                    e = _cut(sig, fs, [o + 0.5 for o, t in zip(raw.annotations.onset, raw.annotations.description) if t == code], 3.0)
                    ep.append(e)
                    hands += [hand] * len(e)
            ep, hands = np.concatenate(ep), np.array(hands)
            keep = clean_relative(ep)
            row["epochs"] = {h: int((hands[keep] == h).sum()) for h in ("left", "right")}
            if min(row["epochs"].values()) < MIN_EPOCHS_PER_HAND:
                raise ValueError(f"few clean epochs {row['epochs']}")
            row["movement"] = motor_subject(ep[keep], fs, hands[keep], CHANNELS)
        except subprocess.CalledProcessError:
            raise
        except Exception as exc:  # noqa: BLE001 - listed and excluded, as pre-registered
            row["movement_why"] = f"{type(exc).__name__}: {exc}"[:200]
        try:
            eyes = {}
            for name, run in (("open", "R01"), ("closed", "R02")):
                sig, fs = _load(get(run))
                e = _cut(sig, fs, np.arange(0, sig.shape[1] / fs - 2 + 1e-9, 2.0), 2.0)
                eyes[name] = e[clean_relative(e)]
                if len(eyes[name]) * 2.0 < MIN_CLEAN_S:
                    raise ValueError(f"only {len(eyes[name]) * 2:.0f} s clean with eyes {name}")
            row["vision"] = visual_subject(eyes["open"], eyes["closed"], fs, CHANNELS)
        except subprocess.CalledProcessError:
            raise
        except Exception as exc:  # noqa: BLE001
            row["vision_why"] = f"{type(exc).__name__}: {exc}"[:200]
    return row


def _odd(s: str) -> dict:
    import mne

    row = {"subject": s, "kind": "ds003061", "hearing": None}
    try:
        with tempfile.TemporaryDirectory() as d:
            base = f"{ODD}/{s}/eeg/{s}_task-P300_run-1"
            ev = _fetch(f"{base}_events.tsv", Path(d) / "ev.tsv")
            on = [float(r["onset"]) for r in csv.DictReader(ev.open(encoding="utf-8"), delimiter="\t") if r["value"] == "standard"]
            sig, fs = _load(mne.io.read_raw_eeglab(_fetch(f"{base}_eeg.set", Path(d) / "a.set"), verbose="error"))
            e = _cut(sig, fs, [o - 0.1 for o in on], 0.5)
            e = e[clean(e)]
            row["sounds"] = len(e)
            if len(e) < MIN_SOUNDS:
                raise ValueError(f"only {len(e)} clean sounds")
            row["hearing"] = auditory_subject(e, fs, 0.1, CHANNELS)
    except subprocess.CalledProcessError:
        raise
    except Exception as exc:  # noqa: BLE001
        row["hearing_why"] = f"{type(exc).__name__}: {exc}"[:200]
    return row


def _one(s: str) -> dict | None:
    """None when a download failed: that is not an exclusion, run again."""
    warnings.filterwarnings("ignore")
    try:
        return _odd(s) if s.startswith("sub-") else _mmi(s)
    except subprocess.CalledProcessError as exc:
        print(s, "download failed", exc.stderr[-200:], flush=True)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "assess"])
    ap.add_argument("rows", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "run":
        done = {json.loads(ln)["subject"] for ln in a.rows.read_text().splitlines()} if a.rows.exists() else set()
        todo = [s for s in [f"sub-{i:03d}" for i in range(1, 14)] + [f"S{i:03d}" for i in range(1, 110)] if s not in done]
        with ProcessPoolExecutor(a.workers) as ex, a.rows.open("a") as f:
            for row in filter(None, ex.map(_one, todo)):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(row["subject"], {k: v for k, v in row.items() if k.endswith("_why")}, flush=True)
        return 0
    res = assess([json.loads(ln) for ln in a.rows.read_text().splitlines()])
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
