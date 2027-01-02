"""Model of the head map on the case page: ten zones, what was marked there and what could not be judged.

A pure function of the case, the result and the regional view (spec docs/superpowers/specs/2026-12-23-findings-map-design.md)."""
from __future__ import annotations

from collections.abc import Mapping

from ..layer3_features.regional import REGIONS, canonical

LEVELS = ("failed", "not_checked", "partial", "checked")       # least to most reliable
# Mains interference is not counted: the detectors run after the notch filter.
UNUSABLE = ("missing", "flat", "artefact", "hf")
UNUSABLE_SHARE = 0.5


def _side_of(channel: str) -> str:
    return "mid" if channel.endswith("z") else ("L" if int(channel[-1]) % 2 else "R")


def _electrodes(view: Mapping | None, names: list) -> tuple[set | None, dict]:
    """(recorded electrodes or None when unknown, electrode -> share of the record unusable for reading)."""
    view = view or {}
    recorded = {canonical(c) for c in (view.get("series") or {}).get("channels") or names or []}
    q = view.get("qual") or {}
    share = q.get("share") or {}
    if recorded and q.get("channels"):                    # increment 223: silent ones are left out of the analysis, not of the head
        recorded |= {canonical(c) for c in q["channels"]}
    bad = {canonical(c): sum(share[k][i] for k in UNUSABLE if k in share) for i, c in enumerate(q.get("channels") or [])}
    return recorded or None, bad


def build_map(case: Mapping, result_json: Mapping, view: Mapping | None, zones: Mapping) -> dict | None:
    if not case["supported"] or case["blocked_reason"]:
        return None
    items = [{**f, "minor": False} for f in case["findings"]] + [{**f, "minor": True} for f in case["minor"]]
    recorded, bad = _electrodes(view, (result_json.get("recording") or {}).get("channel_names"))
    # stated by the user or None; the clinic table assumes "right", so only its "left" is a statement
    hand = ((result_json.get("recording") or {}).get("context") or {}).get("handedness")
    if hand is None and (result_json.get("clinico_eeg") or {}).get("handedness_assumed") == "left":
        hand = "left"
    rows = (result_json.get("clinico_eeg") or {}).get("rows") or []
    out = []
    for region, chans in REGIONS.items():
        for side in ("L", "R"):
            zid = f"{region}_{side}"
            own = [c for c in chans if _side_of(c) == side]
            here = [i for i, f in enumerate(items) if zid in f["zones"] or region in f["midline"]]
            levels = [items[i]["reliability"] for i in here if not items[i]["minor"] and zid in items[i]["zones"]]
            present = own if recorded is None else [c for c in own if c in recorded]
            sided = [j for j in here if zid in items[j]["zones"]]
            poor = bool(present) and all(bad.get(c, 0.0) > UNUSABLE_SHARE for c in present)
            if not present and not sided:
                state = "no_electrodes"
            elif here:
                state = "found"
            elif poor:
                state = "unjudged"
            else:
                state = "empty"
            expected = [{"symptom": r["symptom"], "verdict": r.get("verdict"), "first": region == (r.get("expected_regions") or [None])[0]} for r in rows
                        if region in (r.get("expected_regions") or []) and side in (r.get("expected_sides") or ("L", "R"))]
            out.append({"id": zid, **zones["zones"][zid], "state": state, "findings": here, "expected": expected, "poor": poor,
                        "midline_only": [i for i in here if zid not in items[i]["zones"]],
                        "level": max(levels, key=LEVELS.index) if levels else None})
    return {"zones": out, "items": items,
            "whole_head": [i for i, f in enumerate(items) if f["whole_head"]],
            "unplaced": [i for i, f in enumerate(items) if not (f["whole_head"] or f["zones"] or f["midline"])],
            "duration_s": (result_json.get("recording") or {}).get("duration_s"),
            "reviewed_by_doctor": bool(zones.get("reviewed_by_doctor")),
            "coverage_known": recorded is not None, "quality_known": bool(bad),
            "handedness": hand}
