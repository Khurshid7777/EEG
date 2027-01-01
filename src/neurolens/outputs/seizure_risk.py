"""2HELPS2B seizure risk block of the case page (spec docs/superpowers/specs/2026-12-26-seizure-risk-design.md).

The page asks a doctor every item; what is built here are only the program's own marks shown next to each question.
A hint never answers an item and never adds a point."""
from __future__ import annotations

from collections.abc import Callable, Mapping

from .case_model import side_of

SHORT_S = 3600.0                      # the score of the validation study was read from the first hour


def _hints(item: Mapping, findings: list, fastest: Mapping, link: Callable) -> list:
    out = []
    for f in findings:
        if f["code"] not in item["codes"]:
            continue
        hz, at = fastest.get((f["code"], f["side"]), (None, None))
        if item.get("min_hz"):                               # the frequency question points to the fastest place, not to the surest one
            if not hz or hz <= item["min_hz"]:
                continue
            f = {**f, "t0_best": at}
        out.append({"title": f["title"], "side": f["side"], "n": f["n"], "weak": f["weak"], "reliability": f["reliability"], "curve": link(f),
                    "hz": hz if item.get("min_hz") else None})
    return out


def build_risk(case: Mapping, result_json: Mapping, cfg: Mapping, link: Callable = lambda f: f.get("curve")) -> dict | None:
    rec = result_json.get("recording") or {}
    if not case["supported"] or case["blocked_reason"] or "digitized_from_image" in ((rec.get("quality") or {}).get("flags") or []):
        return None
    fastest: dict[tuple, tuple] = {}
    for e in result_json.get("events") or []:
        hz = (e.get("acns") or {}).get("frequency_hz")
        if hz and not e.get("is_artifact_hypothesis"):
            key = (e["code"], side_of(e))
            fastest[key] = max(fastest.get(key, (0.0, 0.0)), (float(hz), float(e.get("t_start") or 0)))
    findings = [{**f, "weak": False} for f in case["findings"]] + [{**f, "weak": True} for f in case["minor"] + case.get("places", [])]
    items = [{k: i[k] for k in ("id", "points", "who", "name", "what")} | {"needs": i.get("needs"), "searched": bool(i.get("codes")),
             "hints": _hints(i, findings, fastest, link) if i.get("codes") else []} for i in cfg["items"]]
    return {"items": items, "table": cfg["table"], "plan": cfg["plan"], "text": cfg["text"], "short": (rec.get("duration_s") or 0) < SHORT_S,
            "silent": len((result_json.get("electrodes") or {}).get("silent") or []),
            "ictal": any(f["code"].startswith("ictal") for f in findings), "reviewed_by_doctor": bool(cfg.get("reviewed_by_doctor"))}
