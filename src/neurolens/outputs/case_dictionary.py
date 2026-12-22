"""Plain-language dictionary of the case page (configs/case_page_v1.yaml). Text only; reviewed_by_doctor says whether a doctor approved it."""
from __future__ import annotations

from pathlib import Path

import yaml

RELIABILITY = ("checked", "partial", "not_checked", "failed")
_PATH = Path(__file__).resolve().parents[3] / "configs" / "case_page_v1.yaml"


def load_dictionary() -> dict:
    return yaml.safe_load(_PATH.read_text(encoding="utf-8"))
