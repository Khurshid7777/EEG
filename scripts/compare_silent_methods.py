"""Leave silent electrodes out, or fill them from their neighbours? (docs/increment222_protocol.md). Neither was accepted.

    python scripts/compare_silent_methods.py OUT.jsonl choose|check|many [method] [processes]     per-record lines stay out of the repository"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hunt_false_calm_eeg as h
import numpy as np

KINDS = ["one", "three", "left6_flat", "ten_flat"]
MANY = ["ten_flat", "eight", "twelve"]                # docs/increment223_protocol.md
HOW_MANY = {"one": 1, "three": 3, "eight": 8, "twelve": 12}


def dead(kind, names, seed):
    std = [n for n in names if n in h.LEFT + h.TEN + ["Fp2", "F4", "F8", "C4", "T4", "P4", "T6", "O2", "Pz"]]
    if kind in HOW_MANY:
        return [str(x) for x in np.random.default_rng(seed).choice(std, HOW_MANY[kind], replace=False)]
    return h.LEFT if kind == "left6_flat" else h.TEN


def leave_out(sig, silent):
    gone = set(silent)
    keep = [i for i, n in enumerate(sig.channel_names) if n not in gone]
    if len(keep) == len(sig.channel_names):
        return sig
    quality = sig.quality
    if len(quality.per_channel_sqi) == len(sig.channel_names):
        quality = quality.model_copy(update={"per_channel_sqi": [quality.per_channel_sqi[i] for i in keep]})
    return sig.model_copy(update={"signal": np.asarray(sig.signal)[keep], "channel_names": [sig.channel_names[i] for i in keep], "quality": quality})


def fill_silent(sig, silent):
    """The mean of the three nearest living electrodes; an electrode without a known place stays as it is."""
    from neurolens.layer3_features.laplacian import _coords
    from neurolens.layer3_features.regional import canonical

    xy, names = _coords(), [canonical(n) for n in sig.channel_names]
    gone = {canonical(n) for n in silent}
    living = [i for i, n in enumerate(names) if n in xy and n not in gone]
    todo = [i for i, n in enumerate(names) if n in gone and n in xy]
    if not todo or len(living) < 3:
        return sig
    x = np.array(sig.signal)
    for i in todo:
        d = [np.hypot(*(np.asarray(xy[names[j]]) - np.asarray(xy[names[i]]))) for j in living]
        x[i] = np.mean(np.asarray(sig.signal)[[living[k] for k in np.argsort(d, kind="stable")[:3]]], axis=0)
    return sig.model_copy(update={"signal": x})


def one(job):
    from neurolens.contracts.signal import PatientInfo
    from neurolens.datasets.nmt import AMPLITUDE_SCALE
    from neurolens.layer1_ingest import ingest

    i, path, age, kind, method = job
    try:
        s = ingest(path)
        x = np.asarray(s.signal, float) * AMPLITUDE_SCALE
        gone = [] if kind == "clean" else dead(kind, s.channel_names, i)
        x[[s.channel_names.index(n) for n in gone]] = 0
        s = s.model_copy(update={"signal": x.astype(np.float32), "patient": PatientInfo(age_years=age)})
        if gone and method != "K0":
            s = (leave_out if method == "K1" else fill_silent)(s, gone)
        from neurolens.outputs.case_dictionary import load_dictionary
        from neurolens.outputs.case_model import build_case
        from neurolens.pipeline import Pipeline
        from neurolens.pipeline.config_loader import load_configs

        out = Pipeline(provider_pref="deterministic").analyze_signal(s)
        case = build_case(out.result_json, load_dictionary(), load_configs().thresholds)
        score = out.result_json.get("record_score") or {}
        codes = [e["code"] for e in out.result_json["events"]]
        return {"id": i, "kind": kind, "method": method, "verdict": None if case["verdict"] is None else "abnormal" if score.get("abnormal") else "normal", "p": score.get("probability"),
                "focal": codes.count("focal_slowing"), "ictal": codes.count("ictal_ml")}
    except ValueError as e:
        return {"id": i, "kind": kind, "method": method, "verdict": None, "p": None, "focal": 0, "ictal": 0, "error": str(e)[:100]}


def records(part):
    from neurolens.datasets.nmt import NMTClient

    if part == "choose":
        a, n = h.files()
        return [x for x in a if x[2] >= 18][:12] + [x for x in n if x[2] >= 18][:12]
    have = {int(p.stem): str(p) for p in (h.ROOT / "data/nmt").rglob("*.edf")}
    used = set(json.loads((h.ROOT / "docs/increment152_ids.json").read_text())["record_ids"])
    rs = sorted((r for r in NMTClient(h.ROOT / "data/nmt").labels() if r.record_id in have and r.record_id not in used and r.age_years is not None and r.age_years >= 18 and not r.label_conflict), key=lambda r: r.record_id)
    return [(r.record_id, have[r.record_id], r.age_years) for want in (True, False) for r in [r for r in rs if bool(r.abnormal) is want][slice(20, 40) if part == "many" else slice(20)]]


def count(rows):
    clean = {r["id"]: r for r in rows if r["kind"] == "clean"}
    out = {}
    for m in sorted({r["method"] for r in rows if r["kind"] != "clean"}):
        g = [r for r in rows if r["method"] == m and r["kind"] != "clean"]
        ill = [r for r in g if clean[r["id"]]["verdict"] == "abnormal"]
        out[m] = {"n": len(g), "same": sum(r["verdict"] == clean[r["id"]]["verdict"] for r in g), "ill": len(ill), "lost": sum(r["verdict"] != "abnormal" for r in ill),
                  "false_focus": sum(r["focal"] > 0 and not clean[r["id"]]["focal"] for r in g), "ictal_change": float(np.mean([abs(r["ictal"] - clean[r["id"]]["ictal"]) for r in g])),
                  "by_kind": {k: f"{sum(r['verdict'] == clean[r['id']]['verdict'] for r in g if r['kind'] == k)}/{sum(r['kind'] == k for r in g)}" for k in KINDS + MANY[1:] if any(r['kind'] == k for r in g)}}
    return out


if __name__ == "__main__":
    out, part = Path(sys.argv[1]), sys.argv[2]
    methods = ["K0", "K1", "K2"] if part == "choose" else ["K0", sys.argv[3]]
    rs = records(part)
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(one, [(*r, "clean", "K0") for r in rs] + [(*r, k, m) for r in rs for k in (MANY if part == "many" else KINDS) for m in methods]))
    out.write_text("\n".join(json.dumps(r) for r in rows))
    for m, v in count(rows).items():
        print(m, v)
