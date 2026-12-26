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


def load_ui() -> dict:
    """Labels of the page: headings, buttons, legends."""
    return yaml.safe_load(_PATH.with_name("case_page_ui_v1.yaml").read_text(encoding="utf-8"))["ui"]


def ui_texts() -> dict:
    """The same labels as {language: {key: text or {key: text}}}, the form the page reads."""
    def pick(x, g):
        return x[g] if "ru" in x else {k: pick(v, g) for k, v in x.items()}
    return {g: pick(load_ui(), g) for g in ("ru", "uz", "en")}


def load_bedside() -> dict:
    """Short bedside checks per zone (unreviewed until a doctor says otherwise)."""
    return yaml.safe_load(_PATH.with_name("bedside_tests_v1.yaml").read_text(encoding="utf-8"))


def load_risk() -> dict:
    """2HELPS2B seizure risk score: items, published risks and texts (unreviewed until a doctor says otherwise)."""
    return yaml.safe_load(_PATH.with_name("seizure_risk_v1.yaml").read_text(encoding="utf-8"))
