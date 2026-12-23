"""Plain-language dictionary of the case page (configs/case_page_v1.yaml). Text only; reviewed_by_doctor says whether a doctor approved it."""
from __future__ import annotations

from pathlib import Path

import yaml

RELIABILITY = ("checked", "partial", "not_checked", "failed")
_PATH = Path(__file__).resolve().parents[3] / "configs" / "case_page_v1.yaml"


def load_zones() -> dict:
    """Plain-language functions of the ten head zones (unreviewed until a doctor says otherwise)."""
    return yaml.safe_load(_PATH.with_name("zone_functions_v1.yaml").read_text(encoding="utf-8"))


def load_dictionary() -> dict:
    return yaml.safe_load(_PATH.read_text(encoding="utf-8"))


def load_centers() -> dict:
    """Cortical centres and whether each was shown to change the EEG above it (docs/center_evidence_report.md)."""
    return yaml.safe_load(_PATH.with_name("cortex_centers_v1.yaml").read_text(encoding="utf-8"))


def load_bedside() -> dict:
    """Short bedside checks per zone (unreviewed until a doctor says otherwise)."""
    return yaml.safe_load(_PATH.with_name("bedside_tests_v1.yaml").read_text(encoding="utf-8"))
