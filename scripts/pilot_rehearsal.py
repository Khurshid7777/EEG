"""Rehearsal of the shadow pilot on open records (docs/preregistration_increment152.md).

    python scripts/pilot_rehearsal.py ids    docs/increment152_ids.json      # freeze the list (once, before any run)
    python scripts/pilot_rehearsal.py fetch  docs/increment152_ids.json DIR  # DIR/in/*.edf + ages.csv, DIR/truth.csv (kept apart from the input)

The files get neutral names in the order of arrival, so neither the operator nor the form can see the conclusion.
"""
import csv
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from neurolens.datasets.nmt import AMPLITUDE_SCALE, NMTClient

ROOT = Path(__file__).resolve().parents[1]
N, MIN_AGE, SEED = 300, 6, 152


def select(records, fresh, n=N, min_age=MIN_AGE, seed=SEED) -> list[int]:
    """All held-out records of eligible age, filled up to n with normal records opened only once (increment 56), in random order."""
    ok = [r for r in records if r.age_years is not None and r.age_years >= min_age and not r.label_conflict]
    held = sorted(r.record_id for r in ok if r.loc != "train")
    pool = sorted(r.record_id for r in ok if r.record_id in fresh and not r.abnormal and r.loc == "train")
    rng = np.random.default_rng(seed)
    ids = held + [int(i) for i in rng.choice(pool, n - len(held), replace=False)]
    return [int(i) for i in rng.permutation(ids)]


def fix_units(path: Path, scale: float = AMPLITUDE_SCALE) -> None:
    """The NMT headers give a physical range 100 times too small (D43): rewrite the range, leave every sample as it is."""
    b = bytearray(path.read_bytes())
    ns = int(b[252:256])
    for start in (256 + ns * 104, 256 + ns * 112):          # physical minimum, physical maximum
        for i in range(ns):
            at = start + 8 * i
            b[at:at + 8] = f"{float(b[at:at + 8]) * scale:.6f}"[:8].ljust(8).encode("ascii")
    path.write_bytes(b)


def main(argv) -> int:
    cmd, ids_f = argv[1], Path(argv[2])
    c = NMTClient(ROOT / "data/nmt")
    recs = {r.record_id: r for r in c.labels()}
    if cmd == "ids":
        fresh = set(json.loads((ROOT / "docs/increment56_nmt_fresh_ids.json").read_text())["record_ids"])
        ids = select(recs.values(), fresh)
        ids_f.write_text(json.dumps({"seed": SEED, "min_age": MIN_AGE, "n_abnormal": sum(recs[i].abnormal for i in ids), "record_ids": ids}) + "\n")
        return 0
    out = Path(argv[3])
    (out / "in").mkdir(parents=True, exist_ok=True)
    ids = json.loads(ids_f.read_text())["record_ids"]
    name = {i: f"eeg_{n:04d}.edf" for n, i in enumerate(ids, 1)}
    if any(len(v) < 5 for v in c.index().values()):
        c._write_index()

    def get(i):
        if not (out / "in" / name[i]).exists():
            src = Path(c.fetch(c.member_of(recs[i])))
            fix_units(src)
            shutil.move(src, out / "in" / name[i])

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, ids))
    for f, cols, val in ((out / "in/ages.csv", ["file", "age_years"], lambda r: r.age_years), (out / "truth.csv", ["file", "abnormal"], lambda r: int(r.abnormal))):
        with open(f, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows((name[i], val(recs[i])) for i in ids)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
