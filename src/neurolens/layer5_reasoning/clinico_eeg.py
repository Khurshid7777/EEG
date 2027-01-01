"""Clinico-electrographic correlation (increment 90).

Matches the clinician's stated symptoms with the regional EEG findings and reports, per symptom, whether the EEG
supports, weakly supports, partially supports, contradicts, or has no correlate; and lists focal EEG findings that no
symptom explains.  Knowledge base: ``configs/rules/symptom_region_map_v1.yaml`` (textbook-level, NOT validated on
patients, needs neurologist review).  The output is decision support for a physician, never a diagnosis.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Sequence

import yaml

_ROOT = Path(__file__).resolve().parents[3]
KB_VERSION = "symptom_region_map_v1"
FOCAL_CODES = ("spike", "focal_slowing", "lpds", "lrda", "bipds", "ictal_rhythm", "ictal_ml")   # codes of layer4_detect.base.LABELS
_LEFT = ("лев", "left", "chap", "слева")
_RIGHT = ("прав", "right", "o'ng", "ong ", "справа")
_REG_RU = {"frontal": "лобная", "central": "центральная", "temporal": "височная", "parietal": "теменная", "occipital": "затылочная"}
LIMITS = ("Правила сопоставления — на уровне учебников, не проверены на данных пациентов; требуют ревизии неврологом. "
          "Скальповая ЭЭГ малочувствительна к глубинным и малым очагам: отсутствие коррелята не исключает поражения. "
          "Инструмент — поддержка врача, не диагноз.")


def load_kb() -> list[dict]:
    return yaml.safe_load((_ROOT / "configs/rules/symptom_region_map_v1.yaml").read_text(encoding="utf-8"))["entries"]


def _norm(s: str) -> str:
    return s.lower().replace("ё", "е")


def _side_of_text(t: str) -> str | None:
    t = " " + _norm(t) + " "
    l = any(k in t for k in _LEFT)
    r = any(k in t for k in _RIGHT)
    return "L" if l and not r else ("R" if r and not l else None)


def _expected_sides(entry: Mapping, symptom: str, handedness: str) -> tuple[list[str] | None, str]:
    """Cortical side(s) expected for the symptom, and a human-readable basis."""
    lat = entry.get("lateral", "none")
    dom = "R" if handedness == "left" else "L"          # simplification: language lateralised like handedness
    other = "L" if dom == "R" else "R"
    if lat == "none":
        return None, ""
    if lat == "dominant":
        return [dom], f"доминантное полушарие ({'левое' if dom == 'L' else 'правое'}; рука: {'левая' if handedness == 'left' else 'правая'})"
    if lat == "nondominant":
        return [other], f"недоминантное полушарие ({'левое' if other == 'L' else 'правое'})"
    s = _side_of_text(symptom)  # contralateral
    if s is None:
        return None, "сторона симптома не указана"
    return (["R"] if s == "L" else ["L"]), f"контралатерально стороне симптома ({'левой' if s == 'L' else 'правой'})"


# A symptom must not look confirmed by marks that are not trustworthy: the discharge detector failed
# validation, and other low-confidence marks are candidates.  Periodic patterns are kept at any confidence, except
# heartbeats and runs of a few seconds (increment 155).
UNVALIDATED_CODES = ("spike",)
PERIODIC_CODES = ("lpds", "lrda", "bipds")
MIN_EVIDENCE_CONF = 0.5


def eeg_findings(events: Sequence[Mapping], asymmetry: Mapping | None = None, min_conf: float = 0.0, silent: Sequence[str] = ()) -> list[dict]:
    """Focal findings per (region, side): events with located electrodes + flagged alpha asymmetry (weak)."""
    out: dict[tuple, dict] = {}
    for e in events:
        if e.get("code") not in FOCAL_CODES or float(e.get("conf", e.get("confidence", 0)) or 0) < min_conf:
            continue
        if e.get("silent"):                        # increment 223: made on electrodes that gave no signal
            continue
        conf = float(e.get("conf", e.get("confidence", 0)) or 0)
        kind = "unreliable" if e["code"] in UNVALIDATED_CODES or e.get("periodic_doubt") or (conf < MIN_EVIDENCE_CONF and e["code"] not in PERIODIC_CODES) else "event"
        for w in e.get("where") or []:
            key = (w["region"], w["side"], kind)
            d = out.setdefault(key, {"region": w["region"], "side": w["side"], "kind": kind, "codes": {}, "n": 0})
            d["codes"][e["code"]] = d["codes"].get(e["code"], 0) + 1
            d["n"] += 1
    for pair, a in (asymmetry or {}).items():
        flag = (a or {}).get("flag")
        if flag not in ("right>left", "left>right") or set(pair.replace("/", "-").split("-")) & set(silent):
            continue
        first = re.match(r"([A-Za-z]+)(\d)", pair)
        if not first:
            continue
        pref = {"Fp": "frontal", "F": "frontal", "C": "central", "T": "temporal", "P": "parietal", "O": "occipital"}.get(first.group(1))
        if pref:
            low = "L" if flag == "right>left" else "R"   # side with lower alpha
            out[(pref, low, "asym")] = {"region": pref, "side": low, "kind": "alpha_asymmetry", "codes": {"alpha_lower": 1}, "n": 1}
    return list(out.values())


_SIDE_RU = {"L": "слева", "R": "справа", "mid": "по средней линии"}


def _mark_name(code: str) -> str:
    from ..layer4_detect.base import LABELS

    return "альфа слабее, чем с другой стороны" if code == "alpha_lower" else LABELS[code][0] if code in LABELS else code


def correlate(symptoms: Sequence[str], findings: Sequence[Mapping], events: Sequence[Mapping] = (), handedness: str = "right",
              silent: Sequence[str] = ()) -> dict:
    kb = load_kb()
    handedness = handedness if handedness in ("left", "right") else "right"
    rows, used = [], set()
    diffuse_present = any(e.get("code") == "diffuse_slowing" for e in events)
    for sym in symptoms:
        s = _norm(sym)
        entry = next((k for k in kb if any(_norm(st) in s for st in k["stems"])), None)
        if entry is None:
            rows.append({"symptom": sym, "kb": None, "verdict": "unrecognised", "expected": None, "evidence": [],
                         "note": "Симптом не входит в базу сопоставления — оценить вручную."})
            continue
        if entry.get("diffuse"):
            rows.append({"symptom": sym, "kb": entry["id"], "name": entry["name_ru"], "expected": "диффузное замедление",
                         "verdict": "supports" if diffuse_present else "no_eeg_correlate", "evidence": ["diffuse_slowing"] if diffuse_present else [],
                         "note": "Диффузное замедление найдено." if diffuse_present else
                                 "Диффузного замедления не найдено; учесть седацию, метаболические причины и тип записи."})
            continue
        sides, basis = _expected_sides(entry, sym, handedness)
        regs = entry["regions"]
        in_reg = [f for f in findings if f["region"] in regs]
        def ok(f): return sides is None or f["side"] in sides or f["side"] == "mid"
        needs_side = entry.get("lateral") == "contralateral" and sides is None
        strong = [] if needs_side else [f for f in in_reg if f["kind"] == "event" and ok(f)]
        weak = [] if needs_side else [f for f in in_reg if f["kind"] != "event" and ok(f)]
        opposite = [f for f in in_reg if f["kind"] != "unreliable" and sides is not None and f["side"] not in sides and f["side"] != "mid"]
        used.update(id(f) for f in strong + weak)
        if strong:
            v = "supports"
        elif weak:
            v = "weak"
        elif opposite:
            v = "discordant"
            used.update(id(f) for f in opposite)
        elif needs_side and in_reg:
            v = "side_unknown"
            used.update(id(f) for f in in_reg)
        else:
            v = "no_eeg_correlate"
        if v == "side_unknown":
            note = "Сторона симптома не указана — латерализацию проверить нельзя; ЭЭГ-находки в областях: " + ", ".join(
                sorted({f"{_REG_RU[f['region']]} {'лев.' if f['side']=='L' else 'прав.' if f['side']=='R' else 'ср.'}" for f in in_reg})) + "."
        elif v == "discordant":
            note = "Находки есть в ожидаемой области, но с противоположной стороны — проверить сторону симптома, монтаж и возможную двустороннюю/распространённую патологию."
        elif v == "weak":
            note = "Только ненадёжные отметки (разряды, проверку не прошедшие; слабые кандидаты) или асимметрия альфа. Это не подтверждение."
        elif v == "supports":
            note = "Фокальная ЭЭГ-находка в ожидаемой области и с ожидаемой стороны."
        else:
            note = ("Сторона симптома не указана; " if needs_side else "") + "фокальных находок в ожидаемых областях нет; рутинная ЭЭГ может не выявлять очаг (глубинный/малый/интериктально тихий)."
        from ..layer3_features.regional import REGIONS

        here = {c for r in regs for c in REGIONS[r] if c[-1].isdigit() and (sides is None or ("L" if int(c[-1]) % 2 else "R") in sides)}
        if v in ("no_eeg_correlate", "weak") and len(here & set(silent)) * 2 >= max(1, len(here)):
            note += " Датчики в этой области молчали: по этой записи судить нельзя."
        rows.append({"symptom": sym, "kb": entry["id"], "name": entry["name_ru"],
                     "expected": f"{', '.join(_REG_RU[r] for r in regs)}; {basis}" if basis else ", ".join(_REG_RU[r] for r in regs),
                     "expected_sides": sides, "expected_regions": regs, "verdict": v, "note": note,
                     "evidence": [f"{_REG_RU[f['region']]} {_SIDE_RU.get(f['side'], '')}: " + ", ".join(f"{_mark_name(c)}, отметок: {n}" if c != "alpha_lower" else _mark_name(c) for c, n in f["codes"].items()) for f in (strong + weak + opposite)[:6]]})
    unexplained = [f for f in findings if f["kind"] == "event" and id(f) not in used]          # a failed search alone is no finding
    return {"version": KB_VERSION, "handedness_assumed": handedness, "rows": rows,
            "unexplained": [{"region": f["region"], "side": f["side"], "codes": f["codes"]} for f in unexplained],
            "limits": LIMITS}


def clinico_eeg(symptoms: Sequence[str], events: Sequence[Mapping], asymmetry: Mapping | None = None,
                handedness: str | None = None, min_conf: float = 0.0, silent: Sequence[str] = ()) -> dict | None:
    if not symptoms:
        return None
    return correlate(symptoms, eeg_findings(events, asymmetry, min_conf, silent), events, handedness or "right", silent)
