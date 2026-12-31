"""Increment 192: does the silent second opinion agree with the doctors? (docs/increment192_report.md)

    python scripts/compare_opinions.py FOLDER [FOLDER ...]        folders given to the monitor with --out, one or more per patient

Reads answers_*.jsonl and opinion_*.csv; prints numbers only.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

LEVEL, RED_AFTER, RUN = 0.6, 30, 5                 # the rule of docs/preregistration_increment191.md, amendment 1
NEED_YES, NEED_PATIENTS, KEEP, FEWER = 30, 10, 0.90, 0.30


def red(t, present, second, t0, t1):
    """Would the alarm of the window t0..t1 have been red? None: there is no opinion for that time."""
    on = np.concatenate([[0], (present >= 0.7).astype(int), [0]])
    runs = [(a, b) for a, b in zip(np.where(np.diff(on) == 1)[0], np.where(np.diff(on) == -1)[0]) if b - a >= RUN and t[b - 1] >= t0 and t[a] <= t1]
    if not runs:
        return None
    return any(b - a >= RED_AFTER or bool(second[a:b].max() >= LEVEL) for a, b in runs)


def compare(folders):
    out = {k: {"n": 0, "red": 0} for k in ("yes", "no", "unsure")}
    out["without_opinion"], patients = 0, set()
    for folder in map(Path, folders):
        for f in sorted(folder.glob("answers_*.jsonl")):
            last = {}
            for x in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(x)
                if r["type"] == "seizure":
                    last[r["id"]] = r                 # the last answer counts
            key = f.stem.split("_", 1)[1]
            op = folder / f"opinion_{key}.csv"
            rows = list(csv.DictReader(open(op, encoding="utf-8"))) if op.exists() else []
            t, p, q = (np.array([float(r[k]) for r in rows]) for k in ("t_s", "present", "second"))
            for r in last.values():
                c = red(t, p, q, r["t0"], r["t1"])
                if c is None:
                    out["without_opinion"] += 1
                    continue
                out[r["value"]]["n"] += 1
                out[r["value"]]["red"] += c
                patients |= {folder.resolve()} if r["value"] == "yes" else set()
    y, n = out["yes"], out["no"]
    out["patients_with_confirmed"] = len(patients)
    if y["n"] < NEED_YES or len(patients) < NEED_PATIENTS or n["n"] == 0:
        out["decision"] = "мало данных"
    else:
        out["decision"] = "условие выполнено" if y["red"] >= KEEP * y["n"] and n["red"] <= (1 - FEWER) * n["n"] else "условие не выполнено"
    return out


if __name__ == "__main__":
    r = compare(sys.argv[1:])
    for k, name in (("yes", "подтвердилось"), ("no", "ложная"), ("unsure", "не ясно")):
        print(f"{name}: {r[k]['n']}, из них остались бы красными {r[k]['red']}")
    print(f"без записи второго мнения: {r['without_opinion']}; папок с подтверждёнными приступами: {r['patients_with_confirmed']} (нужно {NEED_PATIENTS}, приступов {NEED_YES})")
    print("итог:", r["decision"])
