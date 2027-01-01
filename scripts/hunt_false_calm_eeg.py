"""Spoil recordings with known abnormality and see whether the case page calls them normal in silence (docs/increment220_protocol.md).

    python scripts/hunt_false_calm_eeg.py OUT.jsonl first|second|normal [processes]     per-record lines stay out of the repository"""
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[1]
LEFT, TEN = ["F7", "T3", "T5", "C3", "P3", "O1"], ["Fp1", "F7", "F3", "T3", "C3", "T5", "P3", "O1", "Fz", "Cz"]
NEED, NORMALS = 20, 30


def spoil(x, names, fs, kind, seed):
    x, rng, t = np.array(x, float), np.random.default_rng(seed), np.arange(x.shape[1]) / fs
    at = lambda l: [i for i, n in enumerate(names) if n in l]  # noqa: E731
    if kind == "left6_flat":
        x[at(LEFT)] = 0
    elif kind == "left6_mains":
        for i in at(LEFT):
            x[i] = 80 * np.sin(2 * np.pi * 50 * t + rng.uniform(0, 6)) + rng.normal(0, 2, len(t))
    elif kind == "ten_flat":
        x[at(TEN)] = 0
    elif kind == "off60":
        x[:, int(.4 * x.shape[1]):] = 0
    elif kind == "movement":
        w = int(10 * fs)
        for a in range(0, x.shape[1] - w, 2 * w):
            for i in range(len(x)):
                x[i, a:a + w] += 300 * np.cumsum(rng.normal(0, 1, w)) / np.sqrt(w) + 300 * np.sin(2 * np.pi * rng.uniform(.3, 1.5) * t[:w])
    elif kind == "muscle":
        from scipy.signal import butter, sosfiltfilt

        s = butter(4, [20, min(70, .45 * fs)], "bandpass", fs=fs, output="sos")
        n = sosfiltfilt(s, rng.normal(0, 1, x.shape), axis=1)
        x += 30 * n / n.std(axis=1, keepdims=True)
    elif kind == "gain035":
        x *= .35
    elif kind == "five_min":
        x = x[:, :int(300 * fs)]
    return x


KINDS = ["left6_flat", "left6_mains", "ten_flat", "off60", "movement", "muscle", "gain035", "five_min"]


def files():
    from neurolens.datasets.nmt import NMTClient

    c = NMTClient(ROOT / "data/nmt")
    recs = {r.record_id: r for r in c.labels()}
    have = {int(p.stem): p for p in (ROOT / "data/nmt").rglob("*.edf")}
    ids = sorted(i for i in json.loads((ROOT / "docs/increment152_ids.json").read_text())["record_ids"] if i in have)
    return [(i, str(have[i]), recs[i].age_years) for i in ids if recs[i].abnormal], [(i, str(have[i]), recs[i].age_years) for i in ids if not recs[i].abnormal]


def page(sig):
    from neurolens.outputs.case_dictionary import load_dictionary
    from neurolens.outputs.case_model import build_case
    from neurolens.pipeline import Pipeline
    from neurolens.pipeline.config_loader import load_configs

    out = Pipeline(provider_pref="deterministic").analyze_signal(sig)
    case = build_case(out.result_json, load_dictionary(), load_configs().thresholds)
    score = out.result_json.get("record_score") or {}
    return {"verdict": None if case["verdict"] is None else "abnormal" if score.get("abnormal") else "normal", "said": (case["verdict"] or case["blocked_reason"] or {}).get("ru", "")[:160],
            "warnings": [w["ru"][:120] for w in case["warnings"]], "critical": len(case["critical"])}


def one(job):
    from neurolens.contracts.signal import PatientInfo
    from neurolens.datasets.nmt import AMPLITUDE_SCALE
    from neurolens.layer1_ingest import ingest

    i, path, age, kind = job
    try:
        sig = ingest(path)
        x = np.asarray(sig.signal, float) * AMPLITUDE_SCALE
        sig = sig.model_copy(update={"signal": spoil(x, sig.channel_names, sig.sampling_rate_hz, kind, i).astype(np.float32), "patient": PatientInfo(age_years=age)})
        return {"id": i, "kind": kind, **page(sig)}
    except ValueError as e:
        return {"id": i, "kind": kind, "verdict": None, "said": "отказ: " + str(e)[:140], "warnings": [], "critical": 0}


def main(out: Path, part: str, jobs: int) -> None:
    bad, good = files()
    with ProcessPoolExecutor(jobs) as ex:
        if part == "normal":
            rows = list(ex.map(one, [(*r, "clean") for r in good[:NORMALS]]))
        else:
            clean = list(ex.map(one, [(*r, "clean") for r in bad]))
            use = [r for r, c in zip(bad, clean) if c["verdict"] == "abnormal"]
            use = use[:NEED] if part == "first" else use[NEED:2 * NEED]
            ids = {r[0] for r in use}
            rows = [c for c in clean if c["id"] in ids] + list(ex.map(one, [(*r, k) for r in use for k in KINDS]))
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))


def count(rows: list[dict]) -> dict:
    clean = {r["id"]: r for r in rows if r["kind"] == "clean"}
    res = {}
    for k in KINDS:
        g = [r for r in rows if r["kind"] == k]
        calm = [r for r in g if r["verdict"] == "normal"]
        res[k] = {"n": len(g), "abnormal": sum(r["verdict"] == "abnormal" for r in g), "withheld": sum(r["verdict"] is None for r in g), "calm_told": sum(bool(set(r["warnings"]) - set(clean[r["id"]]["warnings"])) for r in calm)}
        res[k]["silent"] = len(calm) - res[k]["calm_told"]
    return res


if __name__ == "__main__":
    out = Path(sys.argv[1])
    main(out, sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    if sys.argv[2] == "normal":
        print(len(rows), "норм:", sum(r["verdict"] == "normal" for r in rows), "без отклонений; с предупреждениями", sum(bool(r["warnings"]) for r in rows))
    else:
        c = count(rows)
        for k, v in c.items():
            print(k, v)
        print("молчаливых", sum(v["silent"] for v in c.values()), "из", sum(v["n"] for v in c.values()))
