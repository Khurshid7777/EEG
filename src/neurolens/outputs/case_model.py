"""Case page model: a pure function of the analysis result (spec docs/superpowers/specs/2026-12-22-case-page-design.md)."""
from __future__ import annotations

from collections.abc import Mapping

from ..contracts.events import event_channels
from ..layer4_detect.base import LABELS
from ..layer5_reasoning.clinico_eeg import PERIODIC_CODES
from ..pipeline.pipeline import is_routine_recording
from .regional_view import _event_regions

MIN_AGE_YEARS = 18
MINOR_CONF = 0.5                      # display grouping only, not a detection threshold
MAX_TIMES = 200
NEVER_MINOR = ("periodic", "ictal", "suppression")
SURGEON_MISSING = [{"ru": "МРТ", "uz": "MRT"}, {"ru": "видео приступов", "uz": "xurujlar videosi"},
                   {"ru": "нейропсихологическое обследование", "uz": "neyropsixologik tekshiruv"}]
EMPTY = {"ru": "Система не отметила отдельных событий. Это не то же самое, что «здоров».",
         "uz": "Tizim alohida hodisalarni belgilamadi. Bu «sog‘lom» degani emas."}
EMPTY_WEAK = {"ru": "Основных находок нет, есть слабые отметки и варианты (ниже). Это не то же самое, что «здоров».",
              "uz": "Asosiy topilmalar yo‘q, zaif belgilar va variantlar bor (pastda). Bu «sog‘lom» degani emas."}
_SIDE = {"left": "L", "right": "R", "bilateral": "both"}


def _unsupported(rec: Mapping, thresholds) -> dict | None:
    p, ctx = rec.get("patient") or {}, rec.get("context") or {}
    age = p.get("age_years")
    if p.get("postmenstrual_age_weeks") is not None:
        return {"ru": "новорождённые не поддерживаются", "uz": "yangi tug‘ilganlar qo‘llab-quvvatlanmaydi"}
    if age is None:
        return {"ru": "возраст не указан", "uz": "yosh ko‘rsatilmagan"}
    if age < MIN_AGE_YEARS:
        return {"ru": "пациент младше 18 лет", "uz": "bemor 18 yoshdan kichik"}
    if not is_routine_recording(rec.get("duration_s") or 0, thresholds, ctx.get("recording_setting")):
        return {"ru": "это не рутинная ЭЭГ", "uz": "bu rutin EEG emas"}
    return None


def _thin(times: list) -> list:
    """At most MAX_TIMES moments spread evenly over all of them, first and last kept."""
    if len(times) <= MAX_TIMES:
        return times
    return [times[round(i * (len(times) - 1) / (MAX_TIMES - 1))] for i in range(MAX_TIMES)]


def _places(events: list) -> dict:
    """Head-map placement of a group of events: zones by electrode side, midline regions, or the whole head."""
    zones, midline, whole = set(), set(), False
    for e in events:
        where = _event_regions(event_channels(e))
        if (e.get("localization") or {}).get("lateralization") == "generalized":
            # a pattern confined to a few regions on both sides (e.g. frontal) is drawn where its electrodes are
            if not ({"L", "R"} <= {w["side"] for w in where} and len({w["region"] for w in where}) < 4):
                whole = True
                continue
        for w in where:
            (midline if w["side"] == "mid" else zones).add(w["region"] if w["side"] == "mid" else f"{w['region']}_{w['side']}")
    return {"zones": sorted(zones), "midline": sorted(midline), "whole_head": whole}


def _side(e: Mapping) -> str:
    lat = (e.get("localization") or {}).get("lateralization")
    if lat == "generalized":                     # electrodes of a generalised event say nothing about a side
        return "none"
    sides = {w["side"] for w in _event_regions(event_channels(e))} - {"mid"}
    if sides:
        return "both" if len(sides) > 1 else sides.pop()
    return _SIDE.get(lat, "none")


_BASIS = {"ru": (" (Разделение", " (Заключение сформировано"), "uz": (" (Rutin EEG", " (Xulosa qoidalar")}


def _split_verdict(imp: Mapping | None) -> tuple[dict | None, dict | None]:
    """The protocol text = conclusion + how well such conclusions were checked; both are kept."""
    if not imp:
        return None, None
    main, basis = {}, {}
    for lang, marks in _BASIS.items():
        text = imp.get(lang) or ""
        cut = min((i for i in (text.find(m) for m in marks) if i >= 0), default=len(text))
        main[lang], basis[lang] = text[:cut], text[cut:].strip()
    return main, basis if any(basis.values()) else None


def build_case(result_json: Mapping, dictionary: Mapping, thresholds) -> dict:
    rec = result_json.get("recording") or {}
    reason = _unsupported(rec, thresholds)
    case = {"supported": reason is None, "unsupported_reason": reason, "blocked_reason": None, "verdict_basis": None, "empty_note": None,
            "critical": list(result_json.get("critical_findings") or []), "verdict": None, "warnings": [],
            "findings": [], "minor": [], "unexplained_symptoms": [], "clinic": None, "surgeon_missing": list(SURGEON_MISSING),
            "asymmetry": (result_json.get("features") or {}).get("asymmetry_by_pair"),
            "reviewed_by_doctor": bool(dictionary.get("reviewed_by_doctor")), "uz_reviewed": bool(dictionary.get("uz_reviewed"))}
    if reason:
        return case
    flags = (rec.get("quality") or {}).get("flags") or []
    if any(f.startswith("insufficient_eeg_channels:") for f in flags):
        case["blocked_reason"] = {"ru": "мало ЭЭГ-отведений", "uz": "EEG kanallari kam"}
    elif any(f.startswith("amplitude_implausible:") for f in flags):
        case["blocked_reason"] = {"ru": "неправдоподобная амплитуда сигнала (ошибка файла или крайнее подавление)", "uz": "signal amplitudasi haqiqatga to‘g‘ri kelmaydi (fayl xatosi yoki o‘ta bostirilish)"}
    else:
        case["verdict"], case["verdict_basis"] = _split_verdict((result_json.get("report") or {}).get("impression"))

    events = result_json.get("events") or []
    if (result_json.get("montage_check") or {}).get("suspect"):
        case["warnings"].append({"ru": "Возможно, перепутаны подписи электродов (монтаж).", "uz": "Elektrod nomlari chalkashgan bo‘lishi mumkin (montaj)."})
    if "digitized_from_image" in flags:
        case["warnings"].append({"ru": "Сигнал восстановлен из изображения: только для просмотра.", "uz": "Signal rasmdan tiklangan: faqat ko‘rish uchun."})
    if ((result_json.get("regional") or {}).get("artefact_window_fraction") or 0) > 0.5:
        case["warnings"].append({"ru": "Больше половины записи занято артефактами.", "uz": "Yozuvning yarmidan ko‘pi artefakt."})
    n_art = sum(bool(e.get("is_artifact_hypothesis")) or e.get("code") == "ecg_artifact" for e in events)
    if n_art:
        case["warnings"].append({"ru": f"Отметки, похожие на артефакт: {n_art}.", "uz": f"Artefaktga o‘xshash belgilar: {n_art}."})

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
             "whole_record": float(best.get("t_end") or 0) - float(best.get("t_start") or 0) >= 0.5 * (rec.get("duration_s") or float("inf")),
             "title": entry["title"] if entry else {"ru": ru, "uz": uz},
             "reliability": entry["reliability"] if entry else "not_checked",
             "urgent": best.get("group") in NEVER_MINOR, **_places(es)}
        f["times"] = [] if f["whole_record"] else _thin(sorted(float(e.get("t_start") or 0) for e in es))
        f["focal_evidence"] = f["reliability"] != "failed" and (f["conf_best"] >= MINOR_CONF or code in PERIODIC_CODES)
        weak = code == "wicket" or (f["conf_best"] < MINOR_CONF and best.get("group") not in NEVER_MINOR)
        case["minor" if weak else "findings"].append(f)
    case["findings"].sort(key=lambda f: (f["reliability"] == "failed", not f["urgent"], -f["conf_best"]))
    if not case["findings"]:
        case["empty_note"] = EMPTY_WEAK if case["minor"] else EMPTY

    clinic = result_json.get("clinico_eeg")
    if clinic:
        case["clinic"] = clinic
        case["unexplained_symptoms"] = [r["symptom"] for r in clinic.get("rows", [])
                                        if r.get("verdict") in ("unrecognised", "no_eeg_correlate")]
    return case
