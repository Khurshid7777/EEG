"""Atlas of expected EEG patterns by state x region x age, and record checks against it (increment 91).

Knowledge: ``configs/atlas/state_region_age_v1.yaml`` (textbook-level, unreviewed).  The checks compare *measured* values
of the record with the expectation of the patient's age/state and return the exact numbers; they never diagnose.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import yaml

from ..contracts.signal import PatientInfo
from ..layer3_features.norms import NormsEngine

_ROOT = Path(__file__).resolve().parents[3]
ATLAS_VERSION = "state_region_age_v1"
STATES_RU = {"wake_ec": "бодрствование, глаза закрыты", "wake_eo": "бодрствование, глаза открыты/нагрузка", "drowsy": "дремота",
             "n2": "сон N2", "n3": "сон N3", "rem": "REM", "sleep": "сон", "any": "любое"}


def load_atlas() -> list[dict]:
    return yaml.safe_load((_ROOT / "configs/atlas/state_region_age_v1.yaml").read_text(encoding="utf-8"))["entries"]


def expected_for(age_years: Optional[float], pma_weeks: Optional[float] = None, states: Optional[set] = None) -> list[dict]:
    """Atlas rows applicable to the patient (and, if given, to the listed states). Unknown age -> adult rows."""
    out = []
    for e in load_atlas():
        if states is not None and e["state"] not in states and e["state"] != "any":
            continue
        if "pma_min" in e:
            if pma_weeks is not None and e["pma_min"] <= pma_weeks < e["pma_max"]:
                out.append(e)
            continue
        if pma_weeks is not None:
            continue
        age = 30.0 if age_years is None else age_years
        if e["age_min"] <= age < e["age_max"]:
            out.append(e)
    return out


def _mean_rel(regional: Mapping, band: str, region: str) -> Optional[float]:
    return (regional.get("relative_power_by_region", {}).get(band, {}) or {}).get(region)


def _sleep_frontal_delta(view: Mapping) -> Optional[dict]:
    hyp = view.get("hypnogram")
    s = view.get("series") or {}
    if not hyp or "delta" not in (s.get("log10_abs") or {}):
        return None
    ws, n = float(s["win_s"]), int(s["n_windows"])
    names = s["channels"]
    fr = [names.index(c) for c in ("Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8") if c in names]
    oc = [names.index(c) for c in ("O1", "O2") if c in names]
    wins = [i for i in range(n) if int((i + 0.5) * ws // 30) < len(hyp) and hyp[int((i + 0.5) * ws // 30)] == "N3"]
    if len(wins) < 3 or not fr or not oc:
        return {"n_windows": len(wins)}
    d = np.asarray(s["log10_abs"]["delta"], float)
    return {"n_windows": len(wins), "frontal": float(np.nanmean(d[fr][:, wins])), "occipital": float(np.nanmean(d[oc][:, wins]))}


def check_record(view: Mapping, age_years: Optional[float], pma_weeks: Optional[float] = None) -> dict:
    """Measured vs expected for the checkable atlas rows; exact values, with status
    consistent | deviates | observation (асимметрия: только наблюдение) | not_assessable. Neonates: no checks (PMA norms live in the aEEG module)."""
    reg = view.get("regional_summary_cache") or {}
    sleepy = bool(view.get("hypnogram"))
    proc = view.get("procedures") or {}
    rows: list[dict] = []
    if pma_weeks is not None:
        return {"version": ATLAS_VERSION, "age_years": age_years, "pma_weeks": pma_weeks, "rows": [],
                "note": "Неонатальные ожидания по PMA — в модуле aEEG; атлас-проверки для новорождённых не выполняются."}
    patient = PatientInfo(age_years=age_years)
    eng = NormsEngine(yaml.safe_load((_ROOT / "configs/norms/age_norms.yaml").read_text(encoding="utf-8")))
    band, _ = eng.band_for_patient(patient)
    rng = eng.pdr_expected_range(patient)
    # 1. PDR vs age band (needs eyes-closed markers)
    pdr = proc.get("ec_pdr_hz")
    if pdr and rng:
        st = "consistent" if rng[0] <= pdr <= rng[1] else "deviates"
        rows.append({"id": "pdr_age_band", "status": st, "observed": f"ЗДР {pdr:.2f} Гц", "expected": f"{rng[0]:g}–{rng[1]:g} Гц (возрастная полоса «{band}»)",
                     "note": "Измерено на интервалах «глаза закрыты» по отметкам."})
    else:
        rows.append({"id": "pdr_age_band", "status": "not_assessable", "observed": None, "expected": f"{rng[0]:g}–{rng[1]:g} Гц" if rng else None,
                     "note": "Нет отметок «глаза закрыты» или ЗДР не выделен."})
    # 2. alpha reactivity
    r = proc.get("reactive")
    att = proc.get("alpha_attenuation")
    rows.append({"id": "alpha_reactivity", "status": "not_assessable" if r is None else ("consistent" if r else "deviates"),
                 "observed": None if r is None else ("реактивна" + (f" (подавление {att:.2f})" if isinstance(att, (int, float)) else "") if r else "не реактивна"),
                 "expected": "подавление альфа при открывании глаз", "note": "" if r is not None else "Нужны отметки глаза закрыты и открыты."})
    # 3. posterior dominance (record-level relative power; not valid in sleep)
    occ, fro = _mean_rel(reg, "alpha", "occipital"), _mean_rel(reg, "alpha", "frontal")
    if sleepy or occ is None or fro is None:
        rows.append({"id": "posterior_alpha_dominance", "status": "not_assessable", "observed": None, "expected": "затылочная альфа > лобной",
                     "note": "Запись со сном: относительная мощность по областям не применима (D119)." if sleepy else "Нет данных по областям."})
    else:
        rows.append({"id": "posterior_alpha_dominance", "status": "consistent" if occ > fro else "deviates",
                     "observed": f"отн. альфа: затылок {occ:.3f}, лоб {fro:.3f}", "expected": "затылочная > лобной",
                     "note": "По всей записи (в смеси состояний); при бензодиазепинах/бете градиент нарушается."})
    # 4. asymmetry corridor
    asy = view.get("asymmetry_record") or {}
    flagged = {k: v for k, v in asy.items() if v.get("flag")}
    if not asy or all(v.get("low") is None for v in asy.values()):
        rows.append({"id": "asymmetry_corridor", "status": "not_assessable", "observed": None, "expected": "в пределах коридора",
                     "note": "Коридор не применяется (референт записи / мало электродов)."})
    else:
        rows.append({"id": "asymmetry_corridor", "status": "observation" if flagged else "consistent",
                     "observed": ("; ".join(f"{k}: AI {v['ai']:+.2f} (коридор {v['low']:+.2f}…{v['high']:+.2f}, {v['flag']})" for k, v in flagged.items())
                                  or f"все {len(asy)} пар в пределах"), "expected": "в пределах коридора",
                     "note": "Сторона очага не утверждается (инкр. 75). На здоровых записях покоя (eegmat, n=36) хотя бы одна пара вне коридора у 15 (42 %): "
                             "одиночный выход за коридор — не признак патологии."})
    # 5. N3 frontal delta
    sd = _sleep_frontal_delta(view)
    if sd and "frontal" in sd:
        rows.append({"id": "sleep_frontal_delta", "status": "consistent" if sd["frontal"] > sd["occipital"] else "deviates",
                     "observed": f"N3: лоб {sd['frontal']:.2f}, затылок {sd['occipital']:.2f} (log10 мкВ², {sd['n_windows']} окон)",
                     "expected": "лобная абсолютная дельта > затылочной", "note": "Абсолютная log10, не относительная (инкр. 79–80)."})
    elif sleepy:
        rows.append({"id": "sleep_frontal_delta", "status": "not_assessable", "observed": None, "expected": "лобная дельта > затылочной",
                     "note": f"Мало окон N3 ({(sd or {}).get('n_windows', 0)} < 3)."})
    return {"version": ATLAS_VERSION, "age_years": age_years, "pma_weeks": pma_weeks, "age_band": band, "rows": rows}
