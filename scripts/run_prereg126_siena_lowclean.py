"""Increment 126 (exploratory re-analysis, docs/preregistration_increment126.md): inc 125 with min_clean = 6 (instead of 12) in the ictal block only.

    PYTHONPATH=src:scripts python scripts/run_prereg126_siena_lowclean.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src:scripts python scripts/run_prereg126_siena_lowclean.py assess OUT.jsonl RESULT.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg125_siena as r125  # noqa: E402

r125.MIN_CLEAN_I = 6

if __name__ == "__main__":
    r125.main()
