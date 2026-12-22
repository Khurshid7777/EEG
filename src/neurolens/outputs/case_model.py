"""Case page model: a pure function of the analysis result (spec docs/superpowers/specs/2026-12-22-case-page-design.md)."""
from __future__ import annotations

from collections.abc import Mapping

from ..contracts.events import event_channels
from ..layer4_detect.base import LABELS
from ..pipeline.pipeline import is_routine_recording
from .regional_view import _event_regions

MIN_AGE_YEARS = 18
MINOR_CONF = 0.5                      # display grouping only, not a detection threshold
NEVER_MINOR = ("periodic", "ictal", "suppression")
SURGEON_MISSING = ["МРТ", "видео приступов", "нейропсихологическое обследование"]
_SIDE = {"left": "L", "right": "R", "bilateral": "both"}


def _unsupported(rec: Mapping, thresholds) -> str | None:
    p, ctx = rec.get("patient") or {}, rec.get("context") or {}
    age = p.get("age_years")
    if p.get("postmenstrual_age_weeks") is not None:
        return "новорождённые не поддерживаются"
    if age is None:
        return "возраст не указан"
    if age < MIN_AGE_YEARS:
        return "пациент младше 18 лет"
    if not is_routine_recording(rec.get("duration_s") or 0, thresholds, ctx.get("recording_setting")):
        return "это не рутинная ЭЭГ"
    return None


def _side(e: Mapping) -> str:
    sides = {w["side"] for w in _event_regions(event_channels(e))} - {"mid"}
    if sides:
        return "both" if len(sides) > 1 else sides.pop()
    return _SIDE.get((e.get("localization") or {}).get("lateralization"), "none")


def build_case(result_json: Mapping, dictionary: Mapping, thresholds) -> dict:
    rec = result_json.get("recording") or {}
    reason = _unsupported(rec, thresholds)
    case = {"supported": reason is None, "unsupported_reason": reason, "blocked_reason": None,
            "critical": list(result_json.get("critical_findings") or []), "verdict": None, "warnings": [],
            "findings": [], "minor": [], "unexplained_symptoms": [], "clinic": None, "surgeon_missing": list(SURGEON_MISSING),
            "asymmetry": (result_json.get("features") or {}).get("asymmetry_by_pair"),
            "reviewed_by_doctor": bool(dictionary.get("reviewed_by_doctor")), "uz_reviewed": bool(dictionary.get("uz_reviewed"))}
    if reason:
        return case
    flags = (rec.get("quality") or {}).get("flags") or []
    if any(f.startswith("insufficient_eeg_channels:") for f in flags):
        case["blocked_reason"] = "мало ЭЭГ-отведений"
    elif any(f.startswith("amplitude_implausible:") for f in flags):
        case["blocked_reason"] = "неправдоподобная амплитуда сигнала (ошибка файла или крайнее подавление)"
    else:
        case["verdict"] = (result_json.get("report") or {}).get("impression")

    events = result_json.get("events") or []
    if (result_json.get("montage_check") or {}).get("suspect"):
        case["warnings"].append("Возможно, перепутаны подписи электродов (монтаж).")
    if "digitized_from_image" in flags:
        case["warnings"].append("Сигнал восстановлен из изображения: только для просмотра.")
    if ((result_json.get("regional") or {}).get("artefact_window_fraction") or 0) > 0.5:
        case["warnings"].append("Больше половины записи занято артефактами.")
    n_art = sum(bool(e.get("is_artifact_hypothesis")) or e.get("code") == "ecg_artifact" for e in events)
    if n_art:
        case["warnings"].append(f"Отметки, похожие на артефакт: {n_art}.")

    groups: dict[tuple[str, str], list] = {}
    for e in events:
        if not (e.get("is_artifact_hypothesis") or e.get("code") == "ecg_artifact"):
            groups.setdefault((e["code"], _side(e)), []).append(e)
    for (code, side), es in groups.items():
        best = max(es, key=lambda e: float(e.get("confidence") or 0))
        entry = (dictionary.get("entries") or {}).get(code)
        ru, uz = LABELS.get(code, (code, code))
        regions = sorted({w["region"] for e in es for w in _event_regions(event_channels(e))})
        f = {"code": code, "side": side, "regions": regions, "n": len(es), "t0_best": float(best.get("t_start") or 0),
             "conf_best": float(best.get("confidence") or 0), "entry": entry,
             "title": entry["title"] if entry else {"ru": ru, "uz": uz},
             "reliability": entry["reliability"] if entry else "not_checked"}
        weak = code == "wicket" or (f["conf_best"] < MINOR_CONF and best.get("group") not in NEVER_MINOR)
        case["minor" if weak else "findings"].append(f)
    case["findings"].sort(key=lambda f: -f["conf_best"])

    clinic = result_json.get("clinico_eeg")
    if clinic:
        case["clinic"] = clinic
        case["unexplained_symptoms"] = [r["symptom"] for r in clinic.get("rows", [])
                                        if r.get("verdict") in ("unrecognised", "no_eeg_correlate")]
    return case
