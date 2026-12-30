"""Increment 185: which reference of amplitude keeps real seizures visible in a routine-length recording.

    python scripts/assess_alarm_reference.py run CACHE_DIR      python scripts/assess_alarm_reference.py report CACHE_DIR
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
LENGTH, LEADS = 1200, (120, 480)
REFERENCE = {"А": lambda x: np.median(x[:30], axis=0), "Б": lambda x: np.median(x[:300], axis=0), "В": lambda x: np.median(x, axis=0),
             "Г": lambda x: np.minimum(np.median(x[:30], axis=0), np.median(x[:300], axis=0))}


def seizures():
    from neurolens.datasets.chbmit import parse_chbmit_summary
    from neurolens.datasets.siena import parse_siena_seizure_list

    from neurolens.datasets.physionet import _resolve_files

    base = ROOT / "data/physionet"
    for txt in [*sorted(base.glob("siena/*/Seizures-list-*.txt")), base / "chbmit/chb06/chb06-summary.txt"]:
        text = txt.read_text(encoding="utf-8", errors="replace")
        recs = parse_chbmit_summary(text, "chb06") if "chb" in txt.name else parse_siena_seizure_list(text, txt.parent.name)
        recs = recs.values() if isinstance(recs, dict) else recs
        recs = _resolve_files(list(recs), [f"{txt.parent.name}/{p.name}" for p in sorted(txt.parent.glob("*.edf"))])      # "PNO6-1", "PN01.edf" in the lists of Siena
        for r in recs:
            f = txt.parent / Path(str(getattr(r, "file", None) or getattr(r, "record", None) or getattr(r, "file_name", ""))).name
            f = f if f.suffix else f.with_suffix(".edf")
            for s in r.seizures:
                if f.exists():
                    yield f, float(s.onset_s), float(s.offset_s)


def crop(job):
    path, start, end, lead, out = job
    if out.exists():
        return
    import pyedflib

    from neurolens.layer1_ingest.registry import ingest
    from neurolens.contracts.signal import PatientInfo
    from neurolens.layer4_detect import ml_ictal as M
    from neurolens.pipeline import Pipeline

    a = max(0.0, start - lead)
    with pyedflib.EdfReader(str(path)) as r:
        n = min(LENGTH, int(r.getFileDuration() - a))
        if a + lead + 5 > r.getFileDuration() or n < 300:
            print("outside the file:", path.name, start, "of", r.getFileDuration(), flush=True)
            return
        heads, data = [], []
        for i in range(r.signals_in_file):
            fs, lab = int(round(r.getSampleFrequency(i))), r.getLabel(i)
            if fs != int(round(r.getSampleFrequency(0))) or not lab.strip("-. ") or lab in [h["label"] for h in heads]:
                continue
            x = r.readSignal(i, int(a * fs), n * fs)
            hi = float(max(1.0, np.ceil(np.abs(x).max())))
            heads.append({"label": lab, "dimension": r.getPhysicalDimension(i), "sample_frequency": fs, "physical_min": -hi, "physical_max": hi, "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""})
            data.append(x)
    tmp = out.with_suffix(".edf")
    w = pyedflib.EdfWriter(str(tmp), len(data), file_type=pyedflib.FILETYPE_EDF)
    w.setSignalHeaders(heads)
    w.writeSamples(data)
    w.close()
    got, old = {}, M.MLIctalDetector.detect

    def spy(self, sig, features, *args, **kw):
        got["f"] = features
        return old(self, sig, features, *args, **kw)
    M.MLIctalDetector.detect = spy
    Pipeline(provider_pref="deterministic").analyze_signal(ingest(tmp, patient=PatientInfo(age_years=40)))
    M.MLIctalDetector.detect = old
    tmp.unlink()
    f = got["f"]
    keep = {k: np.asarray(getattr(f, k), float) for k in ("epoch_rms", "epoch_band_conc", "epoch_domfreq", "epoch_times")}
    pickle.dump({**keep, "epoch_relpow": {k: np.asarray(v, float) for k, v in f.epoch_relpow.items()}, "sz": (start - a, min(end - a, n)), "file": path.name, "lead": lead}, open(out, "wb"))


def take(d, idx):
    return SimpleNamespace(epoch_rms=d["epoch_rms"][idx].copy(), epoch_band_conc=d["epoch_band_conc"][idx], epoch_domfreq=d["epoch_domfreq"][idx], epoch_relpow={k: v[idx] for k, v in d["epoch_relpow"].items()})


def best(model, M, f, how, a, b):
    """The highest probability of a run that touches the seizure (0: not found)."""
    plain = M.causal_baseline
    M.causal_baseline = lambda x, init=None: plain(x, init=REFERENCE[how](x) if init is None else init)
    try:
        p = model.predict_proba(M.featurize(f))
    finally:
        M.causal_baseline = plain
    return max([q for x, y, q in M.probability_runs(p, 0.3, 15) if x <= b and y >= a], default=0.0)


def judge(path):
    from neurolens.layer4_detect import ml_ictal as M

    model, d = M.load_model(str(ROOT / "configs/models/ictal_gbm_offline_v2.json")), pickle.load(open(path, "rb"))
    n, (a, b) = len(d["epoch_rms"]), d["sz"]
    a, b = int(a), int(b)
    every = np.arange(n)
    ictal = every[a:max(b, a + 5)]
    long = np.concatenate([every[:a], np.resize(ictal, 600), every[b:]])[:n]
    out = {"file": d["file"], "lead": d["lead"], "len": b - a}
    for how in REFERENCE:
        loud = take(d, every)
        loud.epoch_rms[:25] *= 3
        out[how] = {"как есть": best(model, M, take(d, every), how, a, b), "громкое начало": best(model, M, loud, how, a, b), "долгий": best(model, M, take(d, long), how, a, min(n, a + 600))}
    return out


if __name__ == "__main__":
    cache = Path(sys.argv[2])
    cache.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "run":
        jobs = [(f, a, b, lead, cache / f"{f.stem}_{int(a)}_{lead}.pkl") for f, a, b in seizures() for lead in LEADS if a >= lead]
        print(len(jobs), "pieces")
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(crop, jobs))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(judge, sorted(cache.glob("*.pkl"))))
    print(len(rows), "кусков,", len({(r["file"], r["len"]) for r in rows}), "приступов")
    for how in REFERENCE:
        print(how, " | ".join(f"{c}: найдено {sum(r[how][c] > 0 for r in rows)}, красных {sum(r[how][c] >= .8 for r in rows)}" for c in ("как есть", "громкое начало", "долгий")))
