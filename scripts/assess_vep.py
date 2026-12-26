"""Increment 164: reading P100 from an averaged curve, against the cursor of the clinician (docs/preregistration_increment164.md).

    PYTHONPATH=src python scripts/assess_vep.py <VEP_DATASET_STANDARD3_H.zip> dev|test <out.json>

Data: Chakkor et al., VEP_DATASET_STANDARD3 part H, Zenodo 24275988, CC BY 4.0. The curves and labels of single answers stay out of the repository.
"""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = "VEP_DATASET_STANDARD3_H/"


def table(z, name):
    text = z.read(ROOT + name).decode("utf-8")
    return list(csv.DictReader(io.StringIO(text), delimiter="\t" if name.endswith(".tsv") else ","))


def halves_of_people(people):
    """Every second person of each group (sorted by number) is for tuning, the others for the check."""
    out = {"dev": set(), "test": set()}
    for g in ("normal_only", "with_pathological"):
        for k, s in enumerate(sorted(p["subject_id"] for p in people if p["group"] == g)):
            out["test" if k % 2 else "dev"].add(s)
    return out


def read(z, which):
    who = halves_of_people(table(z, "participants.tsv"))[which]
    rows = table(z, "responses.tsv")
    curve = {f: {r["response_id"]: np.array([float(v) for k, v in r.items() if k.startswith("t_")]) for r in table(z, f + ".csv") if r["response_id"] in {q["response_id"] for q in rows if q["subject_id"] in who}}
             for f in ("averages", "subaverage_1", "subaverage_2")}
    return [(r, *(curve[f][r["response_id"]] for f in ("averages", "subaverage_1", "subaverage_2"))) for r in rows if r["subject_id"] in who]


def p100(avg, one, two, polarity):
    from neurolens.layer3_features.evoked import clean, twice

    t = np.arange(len(avg), dtype=float)
    c = [polarity * clean(v, 1000.0, None, 30.0) for v in (avg, one, two)]
    return twice(c[0], np.stack(c[1:]), t, 80, 160, sign=1, apart_ms=8, around=40)


def main(argv):
    from assess_heart_rate import share

    rows = []
    for r, a, b, c in read(zipfile.ZipFile(argv[0]), argv[1]):
        cur = r["p100_cursor_ms"]
        rows.append({"who": r["subject_id"], "label": r["label"], "cursor": None if cur == "n/a" else float(cur), **p100(a, b, c, float(r["p100_polarity_as_stored"]))})
    known = [r for r in rows if r["cursor"] is not None]
    good = [r for r in known if r["trusted"]]
    err = np.array([r["ms"] - r["cursor"] for r in good])
    res = {"answers": len(rows), "with_cursor": len(known), "trusted": share([(r["who"], r["trusted"]) for r in rows]),
           "within5": share([(r["who"], abs(r["ms"] - r["cursor"]) <= 5) for r in good]), "median_error": round(float(np.median(err)), 1),
           "same_side_of_116.8": share([(r["who"], (r["ms"] > 116.8) == (r["cursor"] > 116.8)) for r in good]),
           "trusted_normal": share([(r["who"], r["trusted"]) for r in rows if r["label"] == "normal"]),
           "trusted_pathological": share([(r["who"], r["trusted"]) for r in rows if r["label"] != "normal"])}
    Path(argv[2]).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
