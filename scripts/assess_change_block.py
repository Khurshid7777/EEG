"""Increment 194: how often the block "since the last EEG" speaks of a change in healthy people recorded twice (OpenNeuro ds004148).

    python scripts/assess_change_block.py run DIR        120 recordings, sessions 1 and 3, eyes closed; results stay in DIR
    python scripts/assess_change_block.py report DIR
"""
import json
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def one(job):
    from run_ds004148_serial import BASE, STANDARD_1020, _curl

    from neurolens.contracts.signal import ClinicalContext, PatientInfo
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.pipeline import Pipeline

    sub, ses, age, out = job
    dst = Path(out) / f"{sub}_{ses}.json"
    if dst.exists():
        return
    stem = f"{sub}_ses-session{ses}_task-eyesclosed_eeg"
    try:
        with tempfile.TemporaryDirectory(dir=out) as d:
            for ext in (".vhdr", ".vmrk", ".eeg"):
                _curl(f"{BASE}/{sub}/ses-session{ses}/eeg/{stem}{ext}", Path(d) / f"{stem}{ext}")
            sig = ingest(Path(d) / f"{stem}.vhdr", patient=PatientInfo(age_years=age), context=ClinicalContext(recording_setting="routine"))
            idx = [sig.channel_names.index(c) for c in STANDARD_1020 if c in sig.channel_names]
            sig = sig.model_copy(update={"signal": np.ascontiguousarray(sig.signal[idx]), "channel_names": [sig.channel_names[i] for i in idx]})
            r = Pipeline(provider_pref="deterministic").analyze_signal(sig).result_json
        dst.write_text(json.dumps(r, ensure_ascii=False, default=float), encoding="utf-8")
        return f"{sub} {ses} ok"
    except Exception as exc:  # noqa: BLE001
        return f"{sub} {ses} failed {exc!r}"[:200]


def run(out):
    from run_ds004148_serial import ages

    out.mkdir(parents=True, exist_ok=True)
    a = ages()
    jobs = [(f"sub-{i:02d}", s, a.get(f"sub-{i:02d}"), str(out)) for i in range(1, 61) for s in (1, 3)]
    with ProcessPoolExecutor(4) as pool:
        for x in pool.map(one, jobs):
            if x:
                print(x, flush=True)


def report(out):
    from neurolens.outputs.change_block import build_change, prior_view
    from neurolens.pipeline.config_loader import load_configs
    from neurolens.pipeline.serial import compare, load_limits

    thr, n, marked, diff, flip, new = load_configs().thresholds, 0, 0, 0, 0, Counter()
    for f in sorted(out.glob("*_1.json")):
        g = out / f.name.replace("_1.json", "_3.json")
        if not g.exists():
            continue
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (f, g))
        b["serial_comparison"] = {**compare(a["record_summary"], b["record_summary"], load_limits()), "prior_view": prior_view(a, thr)}
        c = build_change(b, thr)
        n += 1
        marked += any(r["mark"] for r in c["rows"])
        diff += bool(c["now"] or c["before"])
        flip += bool(c["verdict"] and c["verdict"]["before"] != c["verdict"]["now"])
        new.update([("now", x["code"]) for x in c["now"]] + [("before", x["code"]) for x in c["before"]])
    print(f"{n} healthy people: a marked change {marked}, a finding in only one of the two {diff}, another conclusion {flip}")
    print(new.most_common())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](Path(sys.argv[2]))
