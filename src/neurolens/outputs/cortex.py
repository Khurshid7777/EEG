"""Cortical centres and bedside checks for the case page, with what the page may say for each answer.

The page itself only looks the answer up. A check is compared with the EEG marks of its zone only when its centre was shown
to change the EEG above it (spec docs/superpowers/specs/2026-12-23-cortex-exam-design.md)."""
from __future__ import annotations

from collections.abc import Mapping

from .findings_map import LEVELS

_OPPOSITE = {"L": {"ru": "правой", "uz": "o‘ng", "en": "right"}, "R": {"ru": "левой", "uz": "chap", "en": "left"}}


def _say(text: Mapping, side: str) -> dict:
    out = {g: t.replace("{opp}", _OPPOSITE[side][g]) for g, t in text.items()}
    return {g: t[:1].upper() + t[1:] for g, t in out.items()}


def _compare(zone: Mapping, items: list) -> tuple[str, str, str | None]:
    """(text when impaired, text when preserved, reliability of the best mark).

    Only a mark whose zones all lie on this side of the head counts: one that is also on the other side
    points neither to the zone nor to the side. Midline and whole-head marks do not count either."""
    here = [items[i] for i in zone["findings"] if i not in zone["midline_only"]]
    sided = [f for f in here if all(z[-1] == zone["id"][-1] for z in f["zones"])]
    solid = [f["reliability"] for f in sided if not f["minor"] and f["reliability"] != "failed"]
    if solid:
        return "match", "kept", max(solid, key=LEVELS.index)
    if sided:
        return "unreliable", "kept", None
    return ("wide", "kept", None) if here else ("silent", "kept_silent", None)


def build_cortex(case_map: Mapping | None, centers: Mapping, bedside: Mapping) -> dict | None:
    if not case_map:
        return None
    left_handed = case_map["handedness"] == "left"
    tests = []
    for z in case_map["zones"]:
        for t in bedside["tests"]:
            if z["id"] not in t["zones"] + (t.get("left_handed", []) if left_handed else []):
                continue
            center = centers["centers"].get(t["center"]) if t["center"] else None
            linked = bool(center and center["status"] == "confirmed")
            bad, good, level = _compare(z, case_map["items"]) if linked else ("not_linked", "not_linked", None)
            sided = "{opp}" in t["do"]["ru"]             # a check without a side has one mark, wherever it is offered
            tests.append({"key": f"{z['id']}:{t['id']}" if sided else t["id"], "sided": sided, "by_hand": bool(t.get("left_handed")), "id": t["id"], "zone": z["id"], "center": t["center"], "linked": linked,
                          "name": t["name"], "do": _say(t["do"], z["id"][-1]), "normal": t["normal"],
                          "if_impaired": bad, "if_preserved": good, "reliability": level})
    return {"centers": centers["centers"], "tests": tests,
            "reviewed_by_doctor": bool(centers.get("reviewed_by_doctor") and bedside.get("reviewed_by_doctor"))}
