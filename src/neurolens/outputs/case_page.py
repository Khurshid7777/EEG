"""Case page (case.html): offline HTML built from the case model."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

from ..layer3_features.heart_rate import MARKS
from .case_dictionary import load_bedside, load_centers, load_dictionary, load_risk, load_zones, ui_texts
from .case_model import build_case, side_of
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
    return {"href": f"regional_view.html#w={int(t // view['record']['win_s'])}&r=1&at={round(float(t), 1)}&code={finding['code']}", "embedded": has}


def _heart(result_json: Mapping, view: Mapping | None, finding: Mapping) -> dict | None:
    """What the heart rate did around the marks of a suspected seizure (increment 163); None for other findings or without an ECG channel."""
    heart = (view or {}).get("heart")
    if not heart or finding["code"] not in MARKS:
        return None
    near = {(m["code"], m["t0"]): m for m in heart["marks"]}
    got = [near.get((e["code"], round(float(e.get("t_start") or 0), 1))) for e in result_json.get("events") or []
           if e.get("code") == finding["code"] and side_of(e) == finding["side"] and not e.get("is_artifact_hypothesis")]
    got = [m for m in got if m]
    if not got:
        return None
    up = [m for m in got if m["state"] == "rise"]
    best = max(up, key=lambda m: m["peak"] - m["before"], default=None)
    return {"rise": len(up), "judged": sum(m["state"] != "unreadable" for m in got), "unreadable": sum(m["state"] == "unreadable" for m in got),
            "before": best and best["before"], "peak": best and best["peak"], "t0": best and best["t0"]}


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
    for f in case["findings"] + case["minor"] + case["places"]:
        f["curve"], f["heart"] = _curve(view, f), _heart(result_json, view, f)
    case["map"] = build_map(case, result_json, view, load_zones())
    case["cortex"] = build_cortex(case["map"], load_centers(), load_bedside())
    case["risk"] = build_risk(case, result_json, load_risk(), lambda f: _curve(view, f))
    heart = (view or {}).get("heart")
    case["heart"] = {k: heart[k] for k in ("bin_s", "t0", "lo", "hi", "readable", "median")} if case["supported"] and heart and heart["median"] else None
    case["page_id"] = uuid4().hex                            # bedside marks are kept under it, so never reuse one
    p = Path(out_dir) / "case.html"
    p.write_text(render_case(case), encoding="utf-8")
    return p
