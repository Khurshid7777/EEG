"""Increment 171 (H5: the second half of the recording in 40 other healthy people). docs/preregistration_increment171.md
    python scripts/increment171_halves.py WORK      WORK holds pick.json (scripts/assess_bandwidth.py pick)"""
import json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.signal import welch, butter, sosfiltfilt
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
S = Path(sys.argv[1])
NAMES = ['Fp1','Fp2','F7','F3','Fz','F4','F8','T3','C3','Cz','C4','T4','T5','P3','Pz','P4','T6','O1','O2']

def alpha(x, fs):
    x = sosfiltfilt(butter(4, [0.5, 40], 'bandpass', fs=fs, output='sos'), x); x = x - x.mean(0)
    f, P = welch(x, fs, nperseg=int(4 * fs), axis=1, average='median')
    post = [NAMES.index(c) for c in ('P3', 'Pz', 'P4', 'O1', 'O2')]
    return float((P[:, (f >= 8) & (f < 13)].sum(1) / P[:, (f >= 1) & (f < 20)].sum(1))[post].mean())

def one(item):
    from assess_bandwidth import load
    from neurolens.layer1_ingest.electrodes import normalize_channel_name
    from neurolens.pipeline import Pipeline
    sig = load(item)
    x = np.asarray(sig.signal, float); fs = sig.sampling_rate_hz
    names = [normalize_channel_name(c) for c in sig.channel_names]
    out = {"id": item["id"], "halves": []}
    half = x.shape[1] // 2
    for part in (x[:, :half], x[:, half:]):
        r = Pipeline(provider_pref="deterministic", run_ica=False).analyze_signal(sig.model_copy(update={"signal": part, "duration_s": part.shape[1] / fs})).result_json
        score = r.get("record_score") or {}
        out["halves"].append({"p": score.get("probability"), "abnormal": score.get("abnormal"), "model": score.get("model"),
                              "alpha": alpha(part[[names.index(c) for c in NAMES]], fs), "seconds": part.shape[1] / fs})
    return out

if __name__ == "__main__":
    items = [i for i in json.loads((S / 'pick.json').read_text()) if i["set"] == "oslo"]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, items))
    (S / 'halves.json').write_text(json.dumps(rows))
    p = np.array([[h["p"] for h in r["halves"]] for r in rows]); a = np.array([[h["alpha"] for h in r["halves"]] for r in rows])
    ab = np.array([[h["abnormal"] for h in r["halves"]] for r in rows])
    print(len(rows), 'записей по', round(rows[0]["halves"][0]["seconds"]), 'с; модель', {h["model"] for r in rows for h in r["halves"]})
    print('p выше во второй половине у', int((p[:, 1] > p[:, 0]).sum()), '| альфа сзади ниже у', int((a[:, 1] < a[:, 0]).sum()))
    print('медианы p', np.median(p, 0).round(3), 'альфа', np.median(a, 0).round(2), '| отклонения в половинах', ab.sum(0))
