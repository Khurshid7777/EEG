"""Increment 137 (docs/preregistration_increment137.md): fetch the pre-registered records (<=500 MB, amendment A1) of increment 11 and replay each through the
monitor once, caching the epoch streams (resumable).

    PYTHONPATH=src python scripts/run_prereg137_streams.py [CACHE_DIR]     # default out_streams/
"""
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurolens.datasets.physionet import client_for  # noqa: E402
from neurolens.evaluation import ml_eval  # noqa: E402
from neurolens.evaluation.runner import default_config, run_memory_bounded  # noqa: E402


MAX_BYTES = 500_000_000  # Поправка A1: только записи <= 500 МБ


def items():
    files = json.loads((ROOT / "docs/increment11_metrics.json").read_text(encoding="utf-8"))["test_records"]
    out = []
    for f in files:
        db = "chbmit" if f.startswith("chb") else "siena"
        c = client_for(db, "data/physionet")
        ann = next(a for a in c.annotations(f.split("/")[0]) if a.file == f)
        p = c.local_path(ann.file)
        if p.exists() and p.stat().st_size > MAX_BYTES:
            continue
        out.append((db, ann, c))
    return out


def main(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    its = items()
    for db, ann, c in its:
        if not c.is_cached(ann.file):
            print("fetch", ann.file, flush=True)
            c.fetch_many([ann.file], workers=1)
    cfg = default_config()
    todo = []
    for db, ann, c in its:
        p = c.local_path(ann.file)
        cp = ml_eval.stream_cache_path(cache, p, cfg)
        if not cp.exists():
            todo.append((ann, p, cp))
    print(len(its) - len(todo), "cached,", len(todo), "to replay", flush=True)

    def done(res):
        rec, score = res
        cp = next(c for a, _, c in todo if a.file == rec.annotation.file)
        tmp = cp.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(res))
        tmp.replace(cp)
        print("streamed", rec.annotation.file, flush=True)

    run_memory_bounded(ml_eval.stream_and_default, [(a, p, cfg) for a, p, _ in todo],
                       [int(p.stat().st_size * 8) for _, p, _ in todo], 3, done)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out_streams")
