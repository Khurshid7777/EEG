"""Increment 176: does a recording with pauses get another normal/abnormal answer than the same recording without them?

    python scripts/assess_pauses.py run PICK.json OUT.jsonl     (four processes; continues where it stopped)
    python scripts/assess_pauses.py report OUT.jsonl
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
CUT_S, PLACES, PER_SET = 10, (0.25, 0.5, 0.75), 40


def variant(sig, joined: bool):
    from neurolens.contracts.signal import Marker

    x, fs = np.asarray(sig.signal), int(sig.sampling_rate_hz)
    if not joined:
        return sig.model_copy(update={"signal": x[:, :x.shape[1] - CUT_S * len(PLACES) * fs], "markers": []})
    ends = [int(x.shape[1] / fs * q) for q in PLACES]
    keep = np.ones(x.shape[1], bool)
    for e in ends:
        keep[(e - CUT_S) * fs:e * fs] = False
    marks = [Marker(onset_s=float(e - CUT_S * (k + 1)), text=f"boundary (recording paused {CUT_S} s)") for k, e in enumerate(ends)]
    return sig.model_copy(update={"signal": x[:, keep], "markers": marks})


def one(item: dict, joined: bool) -> dict:
    from assess_bandwidth import load
    from neurolens.pipeline import Pipeline

    r = Pipeline(provider_pref="deterministic").analyze_signal(variant(load(item), joined)).result_json
    s = r.get("record_score") or {}            # none when the recording gets no such answer at all
    return {"id": item["id"], "set": item["set"], "joined": joined, "p": s.get("probability"), "abnormal": s.get("abnormal"), "model": s.get("model"),
            "critical": sorted(c["code"] for c in r["critical_findings"]), "codes": sorted({e["code"] for e in r["events"]})}


def run(pick: Path, out: Path) -> None:
    items, seen = [], {}
    for i in json.loads(pick.read_text()):
        seen[i["set"]] = seen.get(i["set"], 0) + 1
        if seen[i["set"]] <= PER_SET:
            items.append(i)
    done = {(r["id"], r["joined"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    with ProcessPoolExecutor(4) as pool, open(out, "a") as fh:
        for job in as_completed([pool.submit(one, i, j) for i in items for j in (True, False) if (i["id"], j) not in done]):
            if job.exception():                    # said at once: an error must not hide until the pool has finished
                print("FAILED", repr(job.exception())[:300], flush=True)
                continue
            fh.write(json.dumps(job.result()) + "\n")
            fh.flush()


def report(out: Path) -> None:
    from scipy.stats import wilcoxon

    rows = {(r["set"], r["id"], r["joined"]): r for r in map(json.loads, out.read_text().splitlines())}
    for s in sorted({k[0] for k in rows}):
        pairs = [(rows[s, i, True], rows[s, i, False]) for t, i, j in rows if t == s and j and (s, i, False) in rows]
        n = len(pairs)
        pairs = [(a, b) for a, b in pairs if a["p"] is not None and b["p"] is not None]
        if len(pairs) < n:
            print(f"{s}: {n - len(pairs)} without an answer in one of the variants")
        d = np.array([a["p"] - b["p"] for a, b in pairs])
        up, down = sum(a["abnormal"] and not b["abnormal"] for a, b in pairs), sum(b["abnormal"] and not a["abnormal"] for a, b in pairs)
        print(f"{s}: {len(pairs)} records; abnormal without pauses {sum(b['abnormal'] for _, b in pairs)}, with {sum(a['abnormal'] for a, _ in pairs)}; "
              f"to abnormal {up}, to normal {down}; shift median {np.median(d):+.4f}, up in {(d > 0).sum()}, largest {d.min():+.3f}..{d.max():+.3f}, "
              f"Wilcoxon p={wilcoxon(d).pvalue:.3g}; critical changed {sum(a['critical'] != b['critical'] for a, b in pairs)}; models {sorted({a['model'] for a, _ in pairs})}")


if __name__ == "__main__":
    run(Path(sys.argv[2]), Path(sys.argv[3])) if sys.argv[1] == "run" else report(Path(sys.argv[2]))
