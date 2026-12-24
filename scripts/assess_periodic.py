"""Increment 155: critical marks of periodic discharges on routine EEG, before and after the rule (docs/preregistration_increment155.md).

    PYTHONPATH=src python scripts/assess_periodic.py normals|others|abnormal|imitation OUT.jsonl     # resumable
    PYTHONPATH=src python scripts/assess_periodic.py summary DIR docs/increment155_assess.json       # DIR holds the four files

The detector sees the same signal as in the pipeline without ICA (as in the earlier NMT checks).
"""
import itertools
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NMT = ROOT / "data/nmt"
XY = {"FP1": (-.3, .95), "FP2": (.3, .95), "F7": (-.8, .6), "F3": (-.4, .5), "FZ": (0, .5), "F4": (.4, .5), "F8": (.8, .6),
      "T3": (-1, 0), "C3": (-.5, 0), "CZ": (0, 0), "C4": (.5, 0), "T4": (1, 0), "T5": (-.8, -.6), "P3": (-.4, -.5), "PZ": (0, -.5),
      "P4": (.4, -.5), "T6": (.8, -.6), "O1": (-.3, -.95), "O2": (.3, -.95)}
GRID = list(itertools.product((40, 70, 120), (75, 150), (.05, .15), (1.2, 2.0), (30, 300)))      # ms, uV, jitter, Hz, s


def labels():
    from neurolens.datasets.nmt import parse_labels

    return {r.record_id: r for r in parse_labels((NMT / "Labels.csv").read_text(encoding="utf-8"))}


def rows20():
    return [r for f in ("increment20_dev", "increment20_metrics_new") for r in json.loads((ROOT / f"docs/{f}.json").read_text())["records"]]


def items(kind):
    if kind == "others":
        from assess_record_signal import clients

        return [(name, rec) for name, c in clients().items() for rec in c.records()]
    lab = labels()
    if kind == "abnormal":
        return [("nmt", (i, True, lab[i].age_years)) for i in sorted(int(p.stem) for p in (NMT / "abnormal").glob("*.edf"))]
    if kind == "normals":
        used = {int(r["record_id"]) for r in rows20()} | {int(i) for i in json.loads((ROOT / "docs/increment152_ids.json").read_text())["record_ids"]}
        return [("nmt", (i, False, lab[i].age_years)) for i in sorted(int(p.stem) for p in (NMT / "normal").glob("*.edf")) if i not in used]
    pool = [int(r["record_id"]) for r in rows20() if not r["abnormal"] and r["age_years"] and r["age_years"] >= 6
            and not set(r["detectors_fired"]) & {"lpds", "bipds", "gpds"}]
    random.Random(155).shuffle(pool)
    return [("imitation", (i, False, lab[i].age_years)) for i in pool[24:64]]                    # the first 24 were for development


def shape(fs, w):
    """Sharp phase of width ``w`` ms at half height, then a slow wave of the other sign."""
    t, s = np.arange(-int(.25 * fs), int(.6 * fs)) / fs, w / 2355
    return -np.exp(-t ** 2 / 2 / s ** 2) + .4 * np.exp(-(t - .06 - 2.2 * s) ** 2 / 2 / (.06 + s) ** 2)


def imitate(x, names, fs, rng, w, uv, cv, f, dur):
    fx, fy = XY[rng.choice(["F7", "T3", "C3", "P3", "F3", "T5", "F8", "T4", "C4", "P4", "F4", "T6"])]
    field = rng.choice([.45, .8])
    gain = np.array([np.exp(-((XY[c.upper()][0] - fx) ** 2 + (XY[c.upper()][1] - fy) ** 2) / 2 / field ** 2) if c.upper() in XY else 0 for c in names])
    n = x.shape[1]
    dur = min(dur, n / fs - 30)
    t0 = rng.uniform(10, n / fs - dur - 10)
    t = t0 + np.cumsum(np.maximum(rng.normal(1 / f, cv / f, int(dur * f) + 1), .4 / f))
    y, h, off = x.copy(), shape(fs, w), int(.25 * fs)
    for q in t[t < t0 + dur]:
        i = int(q * fs) - off
        if 0 <= i and i + h.size < n:
            y[:, i:i + h.size] += uv * rng.uniform(.8, 1.2) * gain[:, None] * h
    return y, t0, dur


_P = {}


def detect(sig, artifacts, with_features=True):
    """Periodic events, marked as in the pipeline: [(event, red before, red now)]."""
    from neurolens.contracts.events import DetectionResult
    from neurolens.critical.safety import scan_critical_findings
    from neurolens.layer3_features.feature_set import compute_features
    from neurolens.layer4_detect.periodic import PeriodicPatternDetector
    from neurolens.pipeline.pipeline import mark_routine_periodic_doubt

    class NoFeatures:
        channel_summary = {}

    cfg, d = _P["cfg"], PeriodicPatternDetector()
    ev = d._periodic_discharges(sig, NoFeatures, cfg.thresholds, artifacts)
    if ev and with_features:                                    # features only decide "+F"
        ev = d._periodic_discharges(sig, compute_features(sig, cfg.filters), cfg.thresholds, artifacts)
    if not ev:
        return None
    r = DetectionResult(events=ev)
    red = lambda: any(c.code.startswith("iic") for c in scan_critical_findings(r))  # noqa: E731
    before = red()
    mark_routine_periodic_doubt(r, 1200.0, sig.patient, cfg.thresholds)
    e = ev[0]
    return {"code": e.code, "hz": e.acns.frequency_hz, "span": [e.t_start, e.t_end], "before": before, "now": red(),
            **{k: e.metadata.get(k) for k in ("artifact_hypothesis", "longest_run_s", "discharge_width_ms", "periodic_doubt")}}


def one(item):
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.artifacts import flag_artifacts
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.config_loader import load_configs
    from neurolens.pipeline.pipeline import rereference

    kind, key = item
    _P.setdefault("cfg", load_configs())
    cfg = _P["cfg"]
    if kind in ("nmt", "imitation"):
        i, abnormal, age = key
        base = {"set": kind, "id": i, "group": "abnormal" if abnormal else "normal", "age": age}
    else:
        base = {"set": kind, "id": key.subject, "group": key.group, "age": key.age_years}
    try:
        if kind in ("nmt", "imitation"):
            s = ingest(NMT / base["group"] / f"{i:07d}.edf")
            s = s.with_signal((s.signal * 100).astype(np.float32))
        else:
            from assess_record_signal import clients

            s = ingest(clients()[kind].fetch(key))
        s = s.model_copy(update={"patient": s.patient.model_copy(update={"age_years": base["age"]})})
        f = apply_filters(s, cfg.filters)
        if kind != "imitation":
            return [{**base, "event": detect(rereference(f, scheme="average"), flag_artifacts(f, mains_hz=cfg.filters.notch_hz))}]
        out = []
        for j, g in enumerate(GRID):
            y, t0, dur = imitate(f.signal.astype(np.float64), f.channel_names, f.sampling_rate_hz, np.random.default_rng([i, j]), *g)
            e = detect(rereference(f.with_signal(y.astype(np.float32)), scheme="average"), None, with_features=False)
            hit = bool(e) and e["span"][0] < t0 + dur and e["span"][1] > t0
            out.append({**base, "grid": g, "event": e, "hit": hit})
        return out
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return [{**base, "error": f"{type(exc).__name__}: {exc}"}]


def cp(k, n):
    from scipy.stats import beta

    return [round(k / n, 4), round(0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)), 4), round(1.0 if k == n else float(beta.ppf(.975, k + 1, n - k)), 4), k, n]


def summary(folder, dst):
    rd = lambda k: [json.loads(x) for x in (Path(folder) / f"{k}.jsonl").read_text().splitlines()]  # noqa: E731
    out = {"errors": []}
    for kind in ("normals", "others", "abnormal"):
        rows = rd(kind)
        out["errors"] += [r for r in rows if "error" in r]
        for g in sorted({(r["set"], r["group"]) for r in rows}):
            q = [r for r in rows if (r["set"], r["group"]) == g and "error" not in r]
            red = [r for r in q if r["event"] and r["event"]["before"]]
            why = {}
            for r in red:
                k = r["event"]["periodic_doubt"] or "still red"
                why[k] = why.get(k, 0) + 1
            out[f"{kind}:{'/'.join(g)}"] = {"red_before": cp(len(red), len(q)), "red_now": cp(sum(r["event"]["now"] for r in red), len(q)), "why": why,
                                            "still_red": [r for r in red if r["event"]["now"]]}
    rows = rd("imitation")
    out["imitation"] = {"all": cp(sum(r["hit"] for r in rows), len(rows)),
                        "wide_and_large": cp(*(lambda q: (sum(r["hit"] for r in q), len(q)))([r for r in rows if r["grid"][0] >= 70 and r["grid"][1] == 150]))}
    for name, ix in (("width_ms", 0), ("uv", 1), ("jitter", 2), ("hz", 3), ("seconds", 4)):
        out["imitation"][name] = {str(v): cp(*(lambda q: (sum(r["hit"] for r in q), len(q)))([r for r in rows if r["grid"][ix] == v])) for v in sorted({r["grid"][ix] for r in rows})}
    h = [r for r in rows if r["hit"] and r["event"]["before"]]
    out["imitation"]["red_before_and_now"] = [len(h), sum(r["event"]["now"] for r in h)]
    healthy = [out[k]["red_now"] for k in ("others:ds003775/C", "others:ds004504/C")]
    out["decision"] = {"P1": out["normals:nmt/normal"]["red_now"][2] <= .02, "P2": sum(x[3] for x in healthy) <= 2,
                       "P4_label_failed": out["imitation"]["wide_and_large"][0] < .5}
    Path(dst).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: ({a: b for a, b in v.items() if a != "still_red"} if isinstance(v, dict) else v) for k, v in out.items()}, ensure_ascii=False, indent=0))


def main(argv):
    if argv[0] == "summary":
        return summary(argv[1], argv[2])
    dst, t = Path(argv[1]), time.time()
    done = {(r["set"], r["id"]) for r in map(json.loads, dst.read_text().splitlines())} if dst.exists() else set()
    todo = [x for x in items(argv[0]) if (x[0], x[1][0] if x[0] in ("nmt", "imitation") else x[1].subject) not in done]
    print(len(todo), "to do", flush=True)
    if "--list" in argv:
        return
    with ProcessPoolExecutor(4) as ex, dst.open("a", encoding="utf-8") as o:
        for rows in ex.map(one, todo):
            o.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            o.flush()
    print("done", round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
