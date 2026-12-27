"""Increment 170: what the case page shows for a healthy person under propofol. docs/preregistration_increment170.md
    python scripts/assess_sedation.py fetch WORK OUTDIR          download ds005620 and keep 19 channels at 200 Hz
    python scripts/assess_sedation.py answers OUTDIR OUT.jsonl   run the program (resumes)
    python scripts/assess_sedation.py report OUT.jsonl RESULT.json"""
import csv
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
BASE = "https://s3.amazonaws.com/openneuro.org/ds005620"
SUBS = [1010, 1016, 1017, 1022, 1024, 1033, 1036, 1045, 1046, 1054, 1055, 1057, 1060, 1061, 1062, 1064, 1067, 1068, 1071, 1074]
FS = 200
RUNS = ("awake", "sed", "sed_told")          # awake; sedated, drug not stated; sedated, propofol stated


def _dl(url, dest):
    subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "4", "-o", str(dest), url], check=True)


def fetch_one(sub, work, out):
    from scipy.signal import resample_poly

    from neurolens.layer1_ingest.electrodes import normalize_channel_name
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.layer1_ingest.registry import ingest

    got = {}
    for state, stems in (("awake", [f"task-awake_acq-EC"]), ("sed", [f"task-sed_acq-rest_run-{k}" for k in (1, 2, 3)])):
        dest = out / f"{sub}_{state}.npz"
        if dest.exists():
            got[state] = True
            continue
        for stem in stems:
            d = work / f"{sub}_{state}"
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            name = f"sub-{sub}_{stem}_eeg"
            try:
                for ext in ("vhdr", "vmrk", "eeg"):
                    _dl(f"{BASE}/sub-{sub}/eeg/{name}.{ext}", d / f"{name}.{ext}")
                sig = ingest(d / f"{name}.vhdr")
                names = [normalize_channel_name(c) for c in sig.channel_names]
                idx = [names.index(c) for c in STANDARD_1020]          # fails loudly if one of the 19 is missing
                x = resample_poly(np.asarray(sig.signal, float)[idx], FS, int(round(sig.sampling_rate_hz)), axis=1)
                np.savez(dest, x=x.astype(np.float32), source=stem)
                got[state] = True
            except Exception as exc:  # noqa: BLE001
                got[state] = f"{stem}: {type(exc).__name__}: {str(exc)[:150]}"
            shutil.rmtree(d, ignore_errors=True)
            if got[state] is True:
                break
    return sub, got


def fetch(work, out):
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    _dl(f"{BASE}/participants.tsv", out / "participants.tsv")
    with ThreadPoolExecutor(3) as pool:
        for f in as_completed([pool.submit(fetch_one, s, work, out) for s in SUBS]):
            print(*f.result(), flush=True)


def ages(out):
    rows = csv.DictReader(open(out / "participants.tsv", encoding="utf-8-sig"), delimiter="\t")
    return {int(r["participant_id"].split("_")[-1]): float(r["age"]) if r["age"].replace(".", "").isdigit() else 25.0 for r in rows}


_PIPE = {}


def one(item):
    from assess_bandwidth import answers_of

    from neurolens.contracts.signal import ClinicalContext, PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.pipeline import Pipeline

    sub, run, path, age = item
    try:
        if not _PIPE:
            _PIPE["p"] = Pipeline(provider_pref="deterministic")
        context = ClinicalContext(sedatives=["propofol"]) if run == "sed_told" else ClinicalContext()
        sig = UnifiedSignal(signal=np.load(path)["x"].astype(float), sampling_rate_hz=FS, channel_names=list(STANDARD_1020),
                            patient=PatientInfo(age_years=age), context=context)
        r = _PIPE["p"].analyze_signal(sig).result_json
        flags = r["recording"]["quality"]["flags"]
        return {"sub": sub, "run": run, **answers_of(r), "critical": sorted({c["code"] for c in r.get("critical_findings") or []}),
                "cut": next((f.split(":", 1)[1].split(",") for f in flags if f.startswith("band_cut:")), []),
                "text": r["report"]["impression"]["ru"][:600]}
    except Exception as exc:  # noqa: BLE001
        return {"sub": sub, "run": run, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def run(out, result):
    age = ages(out)
    have = {(r["sub"], r["run"]) for r in map(json.loads, result.read_text().splitlines()) if "error" not in r} if result.exists() else set()
    todo = [(s, k, str(p), age.get(s, 25.0)) for s in SUBS for k in RUNS if (p := out / f"{s}_{k.split('_')[0]}.npz").exists() and (s, k) not in have]
    with ProcessPoolExecutor(4) as pool, result.open("a") as fh:
        for f in as_completed([pool.submit(one, i) for i in todo]):
            fh.write(json.dumps(f.result(), ensure_ascii=False) + "\n")
            fh.flush()


def report(rows):
    """The pre-registered rules."""
    from assess_bandwidth import GROUPS, has
    from neurolens.layer1_ingest.bandwidth import STRONG

    by = {}
    for r in rows:
        if "error" not in r:
            by.setdefault(r["sub"], {})[r["run"]] = r
    full = [v for v in by.values() if len(v) == len(RUNS)]
    n = len(full)
    res = {"people": n, "errors": [r for r in rows if "error" in r], "conclusion_abnormal": {k: sum(v[k]["abnormal"] for v in full) for k in RUNS},
           "conclusion_class": {k: {c: sum(v[k]["verdict"] == c for v in full) for c in ("normal", "borderline", "abnormal")} for k in RUNS},
           "findings": {}, "critical": {}, "strong_cut": {k: sum(bool(set(v[k]["cut"]) & set(STRONG)) for v in full) for k in RUNS},
           "any_cut": {k: {f: sum(f in v[k]["cut"] for v in full) for f in ("slow_weak", "delta_cut", "fast_weak", "beta_cut")} for k in RUNS}}
    for g in GROUPS:
        res["findings"][g] = {**{k: sum(has(v[k], g) for v in full) for k in RUNS},
                              "appeared_in_sedation": sum(has(v["sed"], g) and not has(v["awake"], g) for v in full)}
    for c in sorted({c for v in full for k in RUNS for c in v[k]["critical"]}):
        res["critical"][c] = {**{k: sum(c in v[k]["critical"] for v in full) for k in RUNS},
                              "appeared_in_sedation": sum(c in v["sed"]["critical"] and c not in v["awake"]["critical"] for v in full)}
    a = res["conclusion_abnormal"]
    res["rules"] = {"conclusion_changes": a["sed"] - a["awake"] >= .20 * n, "stated_drug_still_abnormal": a["sed_told"] >= 4,
                    "appear": [g for g, f in res["findings"].items() if f["appeared_in_sedation"] >= 3] + [c for c, f in res["critical"].items() if f["appeared_in_sedation"] >= 3],
                    "strong_cut_under_sedation": res["strong_cut"]["sed"] > 0}
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        fetch(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "answers":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        res = report([json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()])
        Path(sys.argv[3]).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        print(json.dumps(res, ensure_ascii=False))
