"""Case page (case.html): offline HTML built from the case model."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from .case_dictionary import load_dictionary, load_zones
from .case_model import build_case
from .findings_map import build_map


def _curve(view: Mapping | None, finding: Mapping) -> dict | None:
    """Link to the regional page window, and whether that moment's trace is embedded there.
    A whole-record finding has no moment of its own, hence no link."""
    if not view or finding["whole_record"]:
        return None
    t = finding["t0_best"]
    raw = view.get("raw") or {}
    has = any(s["t0"] <= t < s["t0"] + s["n"] / raw["fs"] for s in raw.get("segments", []))
    return {"href": f"regional_view.html#w={int(t // view['record']['win_s'])}", "embedded": has}


def render_case(case: Mapping) -> str:
    tpl = Path(__file__).with_name("case_page.html").read_text(encoding="utf-8")
    return tpl.replace("/*__DATA__*/null", json.dumps(case, ensure_ascii=False).replace("<", "\\u003c"))


def write_case(out_dir: str | Path, result_json: Mapping, view: Mapping | None, thresholds) -> Path:
    case = build_case(result_json, load_dictionary(), thresholds)
    for f in case["findings"] + case["minor"]:
        f["curve"] = _curve(view, f)
    case["map"] = build_map(case, result_json, view, load_zones())
    p = Path(out_dir) / "case.html"
    p.write_text(render_case(case), encoding="utf-8")
    return p
