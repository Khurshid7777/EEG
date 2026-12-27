"""Increment 169: which answers of the program change when a device cuts frequencies. docs/preregistration_increment169.md
    python scripts/assess_bandwidth.py pick PICK.json            choose the recordings and fetch the NMT ones
    python scripts/assess_bandwidth.py answers PICK.json OUT.jsonl   run the program on every recording and every device (resumes)
    python scripts/assess_bandwidth.py report OUT.jsonl RESULT.json
    python scripts/assess_bandwidth.py signs PICK.json SPECTRA_SEEN.pkl RESULT.json   part B: the signs on recordings not seen when tuning"""
import csv
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
DEVICES = ("orig", "D1", "D2", "D3", "D4", "D5")
GROUPS = {"slowing": ("slowing",), "discharges": ("spike", "sharp", "wicket"), "seizure": ("ictal", "seizure"),
          "periodic": ("periodic", "lpd", "gpd", "bipd", "rda", "rhythmic_delta", "triphasic"), "suppression": ("suppression",)}


def device(name, x, fs):
    """(signal, rate) as this device would have written them."""
    from fractions import Fraction
    from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

    if name == "orig":
        return x, fs
    if name == "D5":
        r = Fraction(100.0 / fs).limit_denominator(1000)
        return resample_poly(x, r.numerator, r.denominator, axis=1), 100.0
    order, hz, kind = {"D1": (1, 1.6, "highpass"), "D2": (2, 5.0, "highpass"), "D3": (4, 30.0, "lowpass"), "D4": (4, 15.0, "lowpass")}[name]
    sos = butter(order, hz, kind, fs=fs, output="sos")
    zi = sosfilt_zi(sos)[:, None, :] * x[:, 0][None, :, None]          # no jump at the first sample
    return sosfilt(sos, x, axis=1, zi=zi)[0], fs


def load(item):
    """The recording as the program gets it, in microvolts."""
    from neurolens.contracts.signal import PatientInfo
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.layer1_ingest.registry import get_ingestor

    path = ROOT / item["path"]
    keep = {"include": lambda c: c in STANDARD_1020 or c in ("A1", "A2", "ECG")} if path.suffix.lower() == ".edf" else {}   # only EDF can skip channels
    sig = get_ingestor(path).read(path, patient=PatientInfo(age_years=item["age"]), **keep)
    if item["set"].startswith("nmt"):
        from neurolens.datasets.nmt_events import AMPLITUDE_SCALE

        sig = sig.model_copy(update={"signal": np.asarray(sig.signal) * AMPLITUDE_SCALE})      # D43: the header range is 100 times too small
    return sig


def verdict_of(result):
    """(abnormal, the class the conclusion shows). The conclusion on the page is the record model's score when there is one
    (amendment 2); `record_summary.impression_abnormal` is only what the rules alone would say."""
    score = result.get("record_score")
    if not score or not score.get("decides"):
        rules = bool((result.get("record_summary") or {}).get("impression_abnormal"))
        return rules, "abnormal" if rules else "normal"
    return bool(score["abnormal"]), "borderline" if score.get("borderline") else "abnormal" if score["abnormal"] else "normal"


def answers_of(result):
    from neurolens.outputs.case_dictionary import load_dictionary
    from neurolens.outputs.case_model import build_case
    from neurolens.pipeline.config_loader import load_configs

    case = build_case(result, load_dictionary(), load_configs().thresholds)
    codes = sorted({f["code"] for f in case["findings"] + case["minor"]})
    abnormal, shown = verdict_of(result)
    return {"abnormal": abnormal, "verdict": shown, "codes": codes, "blocked": bool(case["blocked_reason"]),
            "shown": sorted({f["code"] for f in case["findings"]})}


_PIPE = {}


def one(item):
    from neurolens.pipeline import Pipeline

    out = []
    try:
        if not _PIPE:
            _PIPE["p"] = Pipeline(provider_pref="deterministic")
        sig = load(item)
        for d in item["todo"]:
            x, fs = device(d, np.asarray(sig.signal, float), sig.sampling_rate_hz)
            s = sig.model_copy(update={"signal": x, "sampling_rate_hz": fs})
            out.append({"id": item["id"], "set": item["set"], "device": d, **answers_of(_PIPE["p"].analyze_signal(s).result_json)})
    except Exception as exc:  # noqa: BLE001 - listed in the result
        out.append({"id": item["id"], "set": item["set"], "device": "error", "error": f"{type(exc).__name__}: {exc}"})
    return out


WANT = {"D1": "slow_weak", "D2": "delta_cut", "D3": "fast_weak", "D4": "beta_cut"}


def signs_of(item):
    """Signs of the recording as stored and behind each device."""
    from neurolens.layer1_ingest.bandwidth import band_passport
    from neurolens.layer1_ingest.file_check import STANDARD_1020

    sig = load(item)
    x = np.asarray(sig.signal, float)[[i for i, c in enumerate(sig.channel_names) if c in STANDARD_1020]]
    x = x[:, :int(600 * sig.sampling_rate_hz)]
    out = {"set": item["set"]}
    for d in DEVICES[:5]:
        y, fs = device(d, x, sig.sampling_rate_hz)
        out[d] = band_passport(y, fs)["flags"]
    return out


def signs(pick_f, seen_f, out_f):
    seen = {r[1] for r in pickle.loads(Path(seen_f).read_bytes())}
    items = json.loads(Path(pick_f).read_text())
    greek = [p for p in sorted((ROOT / "data/openneuro/ds004504").rglob("*.set")) if str(p.relative_to(ROOT)) not in seen]
    items += [{"id": p.name, "set": "greek", "age": 65, "path": str(p.relative_to(ROOT))} for p in greek]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(signs_of, items))
    wide = [r for r in rows if r["set"] in ("oslo", "greek")]
    res = {"recordings": len(rows), "by_set": {s: sum(r["set"] == s for r in rows) for s in ("nmt_normal", "nmt_abnormal", "oslo", "greek")},
           "B1": {d: [sum(f in r[d] for r in rows), len(rows)] for d, f in WANT.items()},
           "B1_by_set": {d: {s: [sum(f in r[d] for r in rows if r["set"] == s), sum(r["set"] == s for r in rows)] for s in ("nmt_normal", "nmt_abnormal", "oslo", "greek")}
                         for d, f in WANT.items()},
           "B2": {f: [sum(f in r["orig"] for r in wide), len(wide)] for f in WANT.values()},
           "nmt_as_stored": {f: [sum(f in r["orig"] for r in rows if r["set"].startswith("nmt")), sum(r["set"].startswith("nmt") for r in rows)] for f in WANT.values()}}
    Path(out_f).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False))


def pick(out):
    from neurolens.datasets.nmt import NMTClient

    c, rng = NMTClient(ROOT / "data/nmt"), np.random.default_rng(0)
    held = [r for r in c.labels() if r.loc != "train" and r.age_years is not None and r.age_years >= 6 and not r.label_conflict]
    items = []
    for abnormal, name in ((False, "nmt_normal"), (True, "nmt_abnormal")):
        ids = sorted(r.record_id for r in held if r.abnormal == abnormal)
        chosen = {int(i) for i in rng.choice(ids, 50, replace=False)}
        rows = [r for r in held if r.record_id in chosen]
        with ThreadPoolExecutor(8) as pool:
            paths = list(pool.map(lambda r: c.fetch(c.member_of(r)), rows))
        items += [{"id": f"{r.record_id:07d}", "set": name, "age": r.age_years, "path": str(Path(p).resolve().relative_to(ROOT))} for r, p in zip(rows, paths)]
    seen = {r[1] for r in pickle.loads(Path(sys.argv[3]).read_bytes())} if len(sys.argv) > 3 else set()
    ages = {r["participant_id"]: float(r["age"]) for r in csv.DictReader(open(ROOT / "data/openneuro/ds003775/participants.tsv"), delimiter="\t")}
    fresh = [p for p in sorted((ROOT / "data/openneuro/ds003775").rglob("*.edf")) if str(p.relative_to(ROOT)) not in seen]
    for p in sorted(rng.choice(np.array(fresh, dtype=object), 40, replace=False)):
        who = p.name.split("_")[0]
        items.append({"id": who, "set": "oslo", "age": ages[who], "path": str(p.relative_to(ROOT))})
    Path(out).write_text(json.dumps(items, indent=0))
    print(len(items), "recordings")


def run(pick_f, out_f):
    items = json.loads(Path(pick_f).read_text())
    out = Path(out_f)
    have = {(r["id"], r["set"], r["device"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [i | {"todo": t} for i in items if (t := [d for d in DEVICES if (i["id"], i["set"], d) not in have])]
    with ProcessPoolExecutor(4) as pool, out.open("a") as fh:
        for f in as_completed([pool.submit(one, i) for i in todo]):
            for r in f.result():
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()


def has(row, group):
    return any(any(k in c for k in GROUPS[group]) for c in row["codes"])


def report(rows):
    """The pre-registered rule. rows: lines of `answers`."""
    by = {}
    for r in rows:
        if r["device"] != "error":
            by.setdefault((r["set"], r["id"]), {})[r["device"]] = r
    full = [v for v in by.values() if len(v) == len(DEVICES)]
    res = {"recordings": len(full), "errors": [r for r in rows if r["device"] == "error"], "devices": {},
           "codes_seen": sorted({c for v in full for r in v.values() for c in r["codes"]})}
    for d in DEVICES[1:]:
        flips = [v for v in full if v[d]["abnormal"] != v["orig"]["abnormal"]]
        out = {"verdict": {"changed": len(flips), "share": round(len(flips) / len(full), 3), "to_abnormal": sum(v[d]["abnormal"] for v in flips),
                           "affects": len(flips) / len(full) >= .10, "shown_class_changed": sum(v[d].get("verdict") != v["orig"].get("verdict") for v in full)},
               "findings": {}}
        for s in ("nmt_normal", "nmt_abnormal", "oslo"):
            sub = [v for v in full if v["orig"]["set"] == s]
            out["verdict"][s] = [sum(v["orig"]["abnormal"] for v in sub), sum(v[d]["abnormal"] for v in sub), len(sub)]
        for g in GROUPS:
            had = [v for v in full if has(v["orig"], g)]
            not_had = [v for v in full if not has(v["orig"], g)]
            lost, new = sum(not has(v[d], g) for v in had), sum(has(v[d], g) for v in not_had)
            out["findings"][g] = {"had": len(had), "lost": lost, "without": len(not_had), "appeared": new,
                                  "disappears": lost / len(had) >= .20 if len(had) >= 10 else None,
                                  "appears_falsely": bool(not_had) and new / len(not_had) >= .05}
        out["blocked_new"] = sum(v[d]["blocked"] and not v["orig"]["blocked"] for v in full)
        res["devices"][d] = out
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pick":
        pick(sys.argv[2])
    elif cmd == "signs":
        signs(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "answers":
        run(sys.argv[2], sys.argv[3])
    else:
        res = report([json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()])
        Path(sys.argv[3]).write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(json.dumps(res, ensure_ascii=False))
