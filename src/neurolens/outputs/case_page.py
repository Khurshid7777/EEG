"""Case page (case.html): offline HTML built from the case model."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

from .case_dictionary import load_bedside, load_centers, load_dictionary, load_risk, load_zones, ui_texts
from .case_model import build_case
from .cortex import build_cortex
from .findings_map import build_map
from .seizure_risk import build_risk


def _curve(view: Mapping | None, finding: Mapping) -> dict | None:
    """Link to the regional page window, and whether that moment's trace is embedded there.
    A whole-record finding has no moment of its own, hence no link."""
    if not view or finding["whole_record"]:
        return None
    t = finding["t0_best"]
    raw = view.get("raw") or {}
    has = any(s["t0"] <= t < s["t0"] + s["n"] / raw["fs"] for s in raw.get("segments", []))
    return {"href": f"regional_view.html#w={int(t // view['record']['win_s'])}", "embedded": has}


def _js(value) -> str:
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def render_case(case: Mapping) -> str:
    here = Path(__file__)
    tpl = here.with_name("case_page.html").read_text(encoding="utf-8")
    brain = ""
    if case.get("cortex"):                                   # half a megabyte: only where the brain is shown
        mesh, js, lic = (here.with_name(n).read_text(encoding="utf-8") for n in ("brain_mesh.json", "brain3d.js", "BRAIN_LICENSES.txt"))
        brain = f"const BRAIN_MESH={mesh.strip()};\n{js}\nconst LICENSES={_js(lic)};"
    return tpl.replace("/*__UI__*/{}", _js(ui_texts())).replace("/*__BRAIN__*/", brain).replace("/*__DATA__*/null", _js(case))


def write_case(out_dir: str | Path, result_json: Mapping, view: Mapping | None, thresholds) -> Path:
    case = build_case(result_json, load_dictionary(), thresholds)
    for f in case["findings"] + case["minor"]:
        f["curve"] = _curve(view, f)
    case["map"] = build_map(case, result_json, view, load_zones())
    case["cortex"] = build_cortex(case["map"], load_centers(), load_bedside())
    case["risk"] = build_risk(case, result_json, load_risk(), lambda f: _curve(view, f))
    case["page_id"] = uuid4().hex                            # bedside marks are kept under it, so never reuse one
    p = Path(out_dir) / "case.html"
    p.write_text(render_case(case), encoding="utf-8")
    return p
