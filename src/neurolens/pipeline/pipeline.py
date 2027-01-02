"""Pipeline — orchestrates Layers 1-6 into one analysis (TZ §3, §18.4).

    ingest -> filter/quality/artifacts -> re-reference -> features
    -> detection -> causal reasoning -> critical scan -> mode gate
    -> LLM interpretation (grounded) -> outputs

Layers are called through their contracts, so any layer can be swapped without
touching the others.
"""

from __future__ import annotations

import numpy as np

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..contracts.causal import CausalGraph
from ..contracts.events import DetectionResult
from ..contracts.report import LLMReport, OperatingMode
from ..contracts.signal import ClinicalContext, PatientInfo, UnifiedSignal
from ..critical.safety import note_activation_tests, scan_critical_findings, scan_review_findings
from ..layer1_ingest.bandwidth import STRONG
from ..layer1_ingest.file_check import MIN_DURATION_MIN
from ..layer1_ingest.registry import ingest
from ..layer2_preprocess.artifacts import ArtifactReport, ICAStep, flag_artifacts
from ..layer2_preprocess.bad_channels import detect_bad_channels
from ..layer2_preprocess.filters import apply_filters
from ..layer2_preprocess.montage_engine import MontageEngine, MontagedSignal
from ..layer2_preprocess.reref import rereference
from ..layer2_preprocess.sqi import amplitude_flag, compute_sqi, overall_quality
from ..layer3_features.feature_set import FeatureSet, compute_features
from ..layer3_features.norms import NormsEngine
from ..layer4_detect.registry import default_detectors, run_detectors
from ..layer5_reasoning.physiology import PhysiologyEngine
from ..layer5_reasoning.rules_engine import build_causal_graph
from ..layer6_interpret.grounding import validate_grounding
from ..layer6_interpret.llm_base import (
    ModeGateResult,
    build_llm_input,
    evaluate_mode_b_gate,
)
from ..layer6_interpret.factory import make_provider
from ..layer6_interpret.protocol import render_protocol
from ..outputs.causal_plot import plot_causal_graph
from ..outputs.json_out import build_result_json, save_json
from ..outputs.pdf_report import build_pdf_report
from ..outputs.plots import plot_dsa_aeeg, plot_montage_with_events
from ..outputs.topomap import plot_band_topomaps
from .config_loader import ConfigBundle, load_configs


def is_routine_recording(duration_s: float, thr, setting: str | None = None) -> bool:
    """Routine EEG: explicit ``recording_setting``, else shorter than
    ``thresholds.routine_max_duration_s`` (45 min)."""
    if setting is not None:
        return setting == "routine"
    return bool(duration_s) and duration_s < thr.routine_max_duration_s


def mark_routine_ictal_candidates(detection, duration_s: float, patient, thr,
                                  setting: str | None = None) -> int:
    """Increment 20: the learned seizure detector was trained and validated on long-term
    monitoring (CHB-MIT, Siena); on routine EEG (NMT) it fired in 92% of normal recordings
    and rated them as often as abnormal ones >= 0.5. On routine-length recordings its events
    are therefore candidates for review: they stay in the report and the critical list
    (worded as candidates) but do not decide the impression or the seizure burden."""
    routine = is_routine_recording(duration_s, thr, setting)
    if not thr.ictal_ml_routine_uncertain or patient.postmenstrual_age_weeks is not None or not routine:
        return 0
    n = 0
    for e in detection.events:
        if e.code == "ictal_ml":
            e.metadata["review_candidate"] = "routine_eeg_unvalidated"
            n += 1
    if n:
        from ..layer4_detect.seizure_burden import compute_seizure_burden

        detection.seizure_burden = compute_seizure_burden(detection, duration_s, neonate=False)
    return n


def mark_routine_periodic_doubt(detection, duration_s: float, patient, thr, setting: str | None = None) -> int:
    """Increment 155: the 'periodic discharges' of normal routine EEGs were heartbeats, or runs of a few seconds from
    different minutes reported as one long pattern (ACNS: at least 10 s). Such events stay in the report with the reason
    in ``periodic_doubt``; they are not critical and not urgent. What the conclusion is based on does not change."""
    if (not thr.periodic_routine_doubt or patient.postmenstrual_age_weeks is not None
            or not is_routine_recording(duration_s, thr, setting)):
        return 0
    n = 0
    for e in detection.events:
        run, width = e.metadata.get("longest_run_s"), e.metadata.get("discharge_width_ms")
        if e.code not in ("lpds", "bipds", "gpds") or run is None:
            continue
        if e.metadata.get("artifact_hypothesis") == "ecg" and width is not None and width <= thr.pd_ecg_width_ms_max:
            e.metadata["periodic_doubt"] = "heartbeat"
        elif run < thr.pd_min_duration_s:
            e.metadata["periodic_doubt"] = "brief"
        n += "periodic_doubt" in e.metadata
    return n


def replace_routine_periodic(detection, events: list):
    """Increment 156: the detection shown to the reader, with the periodic discharges of the second detector instead of the
    first one's. "Triphasic waves" need periodic discharges over the whole head at the same time (ACNS 2021)."""
    gpds = [(e.t_start, e.t_end) for e in events if e.code == "gpds"]
    keep = [e for e in detection.events if e.code not in ("lpds", "gpds", "bipds") and not (
        e.code == "triphasic_waves" and not any(a < e.t_end and b > e.t_start for a, b in gpds))]
    return detection.model_copy(update={"events": keep + events})


def _rule_findings(imp) -> tuple[str, str, str | None]:
    """Rule-based impression text without its own "conclusion" heading, so that the final
    text carries exactly one conclusion (increment 151)."""
    return imp.ru.removeprefix("Заключение: "), imp.uz.removeprefix("Xulosa: "), imp.en and imp.en.removeprefix("Conclusion: ")


def apply_record_score(report, summary: dict, p: float, icfg, reasons: list | None = None,
                       noage_model: bool | None = None) -> dict:
    """Attach the record-level score; when the pre-registered decision enabled it
    (``record_model_decides``) the score, not single findings, decides normal/abnormal and
    the rule findings are listed for review."""
    from ..contracts.report import Bilingual

    import math

    thr = icfg.threshold_for(summary.get("age_years"), noage_model=noage_model)
    abnormal = p >= thr
    lg = lambda v: math.log(min(max(v, 1e-6), 1 - 1e-6) / (1 - min(max(v, 1e-6), 1 - 1e-6)))  # noqa: E731
    borderline = icfg.record_borderline_logit > 0 and abs(lg(p) - lg(thr)) < icfg.record_borderline_logit
    score = {"probability": round(p, 3), "threshold": thr, "abnormal": abnormal, "borderline": borderline,
             "decides": bool(icfg.record_model_decides), "reasons": reasons or []}
    kept = sorted(set(icfg.record_model_cannot_clear) & set(summary.get("pathologic_nodes") or []))
    if icfg.record_model_decides and kept and (not abnormal or borderline):
        # the score was learned on routine waking EEG and cannot overrule these findings (D68)
        score.update(abnormal=True, borderline=False, model_abnormal=abnormal, model_borderline=borderline,
                     kept_rule_findings=kept)
        if report.impression is not None:
            imp = report.impression
            rules_ru, rules_uz, rules_en = _rule_findings(imp)
            report.impression = Bilingual(
                ru=f"Заключение: отклонения — находка правил ({', '.join(kept)}) не может быть отменена "
                   f"совокупной оценкой записи ({p:.2f} при пороге {thr:.2f}), обученной на рутинной ЭЭГ "
                   f"бодрствования. Находки по правилам: {rules_ru}",
                uz=f"Xulosa: og‘ishlar — qoidalar topilmasi ({', '.join(kept)}) uyg‘oqlikdagi oddiy EEG’da "
                   f"o‘rgatilgan umumiy baho ({p:.2f}, chegara {thr:.2f}) bilan bekor qilinmaydi. "
                   f"Qoidalar bo‘yicha topilmalar: {rules_uz}",
                en=rules_en and f"Conclusion: abnormal: a rule finding ({', '.join(kept)}) cannot be overruled by the overall "
                                f"score of the recording ({p:.2f}, threshold {thr:.2f}), which was trained on routine waking EEG. "
                                f"Findings by the rules: {rules_en}")
        return score
    if icfg.record_model_decides and borderline and report.impression is not None:
        rules_ru, rules_uz, rules_en = _rule_findings(report.impression)
        report.impression = Bilingual(
            ru=f"Заключение: пограничная совокупная оценка записи ({near(p, thr)} при пороге {near(thr, p)}) — "
               f"вывод «норма/отклонения» неустойчив и требует решения врача. Находки по правилам: {rules_ru}",
            uz=f"Xulosa: yozuvning chegaraviy umumiy bahosi ({near(p, thr)}, chegara {near(thr, p)}) — "
               f"«norma/og‘ish» xulosasi beqaror, shifokor qarori zarur. Qoidalar bo‘yicha topilmalar: {rules_uz}",
            en=rules_en and f"Conclusion: borderline overall score of the recording ({near(p, thr)}, threshold {near(thr, p)}): the "
                            "normal/abnormal result is unstable and needs a physician's decision. "
                            f"Findings by the rules: {rules_en}")
        return score
    if icfg.record_model_decides and report.impression is not None and abnormal != summary["impression_abnormal"]:
        rules_ru, rules_uz, rules_en = _rule_findings(report.impression)
        why_ru = ("; главные доводы оценки: " + ", ".join(r["label_ru"] for r in reasons)) if reasons else ""
        why_uz = ("; bahoning asosiy dalillari: " + ", ".join(r["label_uz"] for r in reasons)) if reasons else ""
        named = [r["label_en"] for r in reasons or [] if r.get("label_en")]
        why_en = "; main reasons for the score: " + ", ".join(named) if named else ""
        if abnormal:
            report.impression = Bilingual(
                ru=f"Заключение: признаки отклонений по совокупной оценке записи ({p:.2f} ≥ {thr:.2f}{why_ru}); "
                   f"отдельные находки не достигают критериев — требуется просмотр врачом. По правилам: {rules_ru}",
                uz=f"Xulosa: yozuvning umumiy bahosi bo‘yicha og‘ish belgilari ({p:.2f} ≥ {thr:.2f}{why_uz}); "
                   f"alohida topilmalar mezonlarga yetmaydi — shifokor ko‘rigi zarur. Qoidalar bo‘yicha: {rules_uz}",
                en=rules_en and f"Conclusion: signs of abnormality by the overall score of the recording ({p:.2f} ≥ {thr:.2f}{why_en}); "
                                f"no single finding meets the criteria; physician review is required. By the rules: {rules_en}")
        else:
            report.impression = Bilingual(
                ru=f"Заключение: по совокупной оценке записи ({p:.2f} < {thr:.2f}) вероятнее норма. "
                   f"Правила с этой оценкой расходятся и отмечают возможные отклонения — проверьте их: {rules_ru}",
                uz=f"Xulosa: yozuvning umumiy bahosi bo‘yicha ({p:.2f} < {thr:.2f}) norma ehtimoli yuqori. "
                   f"Qoidalar bu bahoga mos kelmaydi va ehtimoliy og‘ishlarni ko‘rsatadi — tekshiring: {rules_uz}",
                en=rules_en and f"Conclusion: by the overall score of the recording ({p:.2f} < {thr:.2f}) normal is more likely. "
                                f"The rules disagree with this score and flag possible abnormalities; check them: {rules_en}")
    return score


def _impression_with_validation(imp, icfg, decided_by_record_model: bool | None = None, by_signal: bool = False):
    """Append what is known about the normal/abnormal conclusion on routine EEG
    (configs/impression.yaml, increment 17). The numbers belong to whoever decided: the
    record-level model (increment 22) or the rules (``rule_specificity``/``rule_sensitivity``)."""
    from ..contracts.report import Bilingual

    if decided_by_record_model is False and icfg.record_model_decides:
        if icfg.rule_specificity is None or icfg.rule_sensitivity is None:
            return Bilingual(
                ru=imp.ru + " (Заключение сформировано правилами; для этой записи (длительный мониторинг "
                            "или модель недоступна) проверенных показателей нет — решает врач.)",
                uz=imp.uz + " (Xulosa qoidalar asosida; bu yozuv uchun tekshirilgan ko‘rsatkichlar yo‘q — "
                            "shifokor hal qiladi.)",
                en=imp.en and imp.en + " (The conclusion was made by rules; for this recording (long-term monitoring or the model is "
                                       "unavailable) there are no verified performance figures; the physician decides.)")
        ru = (f" (Заключение сформировано правилами; на рутинной ЭЭГ их проверенные показатели: "
              f"специфичность {icfg.rule_specificity:.2f}, чувствительность {icfg.rule_sensitivity:.2f}.)")
        uz = (f" (Xulosa qoidalar asosida; rutin EEGda ularning ko‘rsatkichlari: "
              f"o‘ziga xoslik {icfg.rule_specificity:.2f}, sezgirlik {icfg.rule_sensitivity:.2f}.)")
        en = (f" (The conclusion was made by rules; their verified performance on routine EEG: "
              f"specificity {icfg.rule_specificity:.2f}, sensitivity {icfg.rule_sensitivity:.2f}.)")
        return Bilingual(ru=imp.ru + ru, uz=imp.uz + uz, en=imp.en and imp.en + en)
    s = icfg.record_signal
    if by_signal and icfg.routine_validated and s.test_specificity and s.test_sensitivity:
        (sp, sl, sh, sn), (se, el, eh, en_) = s.test_specificity, s.test_sensitivity
        a, b = s.independent_specificity or (None, None)
        more = ("", "", "") if a is None else (f" У здоровых людей в других центрах специфичность {a:.2f}–{b:.2f}.",
                                                f" Boshqa markazlardagi sog‘lom odamlarda o‘ziga xoslik {a:.2f}–{b:.2f}.",
                                                f" In healthy people at other centers specificity was {a:.2f}–{b:.2f}.")
        return Bilingual(
            ru=imp.ru + (f" (Разделение «норма/отклонения» проверено на записях, не участвовавших в обучении, того же центра (NMT): "
                         f"специфичность {sp:.2f} (95% ДИ {sl:.2f}–{sh:.2f}, n = {sn}), чувствительность {se:.2f} "
                         f"({el:.2f}–{eh:.2f}, n = {en_}).{more[0]} Чувствительность вне NMT не измерена.)"),
            uz=imp.uz + (f" («Norma/og‘ish» ajratilishi shu markazning (NMT) o‘qitishda qatnashmagan yozuvlarida tekshirilgan: "
                         f"o‘ziga xoslik {sp:.2f} (95% CI {sl:.2f}–{sh:.2f}, n = {sn}), sezgirlik {se:.2f} "
                         f"({el:.2f}–{eh:.2f}, n = {en_}).{more[1]} NMT dan tashqarida sezgirlik o‘lchanmagan.)"),
            en=imp.en and imp.en + (f" (Normal/abnormal separation was checked on recordings of the same center (NMT) that took no part in "
                                    f"training: specificity {sp:.2f} (95% CI {sl:.2f}–{sh:.2f}, n = {sn}), sensitivity {se:.2f} "
                                    f"({el:.2f}–{eh:.2f}, n = {en_}).{more[2]} Sensitivity outside NMT has not been measured.)"))
    if (icfg.routine_validated and icfg.specificity is not None and icfg.sensitivity is not None
            and icfg.fresh_specificity is not None and icfg.fresh_ci95 is not None and icfg.fresh_n):
        lo, hi = icfg.fresh_ci95
        low_ru = " — ниже целевых 0.72" if icfg.fresh_below_target else ""
        low_uz = " — 0.72 maqsaddan past" if icfg.fresh_below_target else ""
        low_en = ", below the target of 0.72" if icfg.fresh_below_target else ""
        ind_ru = ind_uz = ind_en = ""
        if icfg.independent_specificity is not None:
            a, b = icfg.independent_specificity
            ind_ru = f" На независимых центрах специфичность {a:.2f}–{b:.2f}."
            ind_uz = f" Mustaqil markazlarda o‘ziga xoslik {a:.2f}–{b:.2f}."
            ind_en = f" At independent centers specificity was {a:.2f}–{b:.2f}."
        ru = (f" (Разделение «норма/отклонения» на рутинной ЭЭГ: на {icfg.fresh_n} ранее не использовавшихся нормальных "
              f"записях того же центра (NMT) специфичность {icfg.fresh_specificity:.3f} "
              f"(95% ДИ {lo:.2f}–{hi:.2f}){low_ru}; на оценочной части NMT {icfg.specificity:.2f} / "
              f"{icfg.sensitivity:.2f} — пороги подбирались по этим данным, оценка оптимистична."
              f"{ind_ru} Чувствительность вне NMT не измерена.)")
        uz = (f" (Rutin EEGda «norma/og‘ish» ajratilishi: shu markazning (NMT) avval ishlatilmagan {icfg.fresh_n} ta "
              f"normal yozuvida o‘ziga xoslik {icfg.fresh_specificity:.3f} "
              f"(95% CI {lo:.2f}–{hi:.2f}){low_uz}; NMT baholash qismida {icfg.specificity:.2f} / "
              f"{icfg.sensitivity:.2f} — bo‘sag‘alar shu ma'lumotlarga moslangan, baho optimistik."
              f"{ind_uz} NMT dan tashqarida sezgirlik o‘lchanmagan.)")
        en = (f" (Normal/abnormal separation on routine EEG: on {icfg.fresh_n} previously unused normal recordings from the "
              f"same center (NMT) specificity was {icfg.fresh_specificity:.3f} (95% CI {lo:.2f}–{hi:.2f}){low_en}; on the NMT "
              f"evaluation part {icfg.specificity:.2f} / {icfg.sensitivity:.2f}: thresholds were tuned on these data, so this "
              f"estimate is optimistic.{ind_en} Sensitivity outside NMT has not been measured.)")
    elif icfg.routine_validated and icfg.specificity is not None and icfg.sensitivity is not None:
        ru = (f" (Разделение «норма/отклонения» на рутинной ЭЭГ проверено на внешних данных: "
              f"специфичность {icfg.specificity:.2f}, чувствительность {icfg.sensitivity:.2f}.)")
        uz = (f" (Rutin EEGda «norma/og‘ish» ajratilishi tashqi ma'lumotlarda tekshirilgan: "
              f"o‘ziga xoslik {icfg.specificity:.2f}, sezgirlik {icfg.sensitivity:.2f}.)")
        en = (f" (Normal/abnormal separation on routine EEG was checked on external data: "
              f"specificity {icfg.specificity:.2f}, sensitivity {icfg.sensitivity:.2f}.)")
    else:
        ru = (" (Автоматическое разделение «норма/отклонения» на рутинной ЭЭГ не прошло проверку — "
              "заключение формирует врач по просмотру записи.)")
        uz = (" (Rutin EEGda avtomatik «norma/og‘ish» ajratilishi tekshiruvdan o‘tmagan — xulosani "
              "shifokor yozuvni ko‘rib chiqib chiqaradi.)")
        en = (" (Automatic normal/abnormal separation on routine EEG did not pass the check; the physician makes the "
              "conclusion after reviewing the recording.)")
    return Bilingual(ru=imp.ru + ru, uz=imp.uz + uz, en=imp.en and imp.en + en)


MIN_SIGNAL_S = 4.0    # one analysis window
# increment 223: so many silent electrodes are left out of the analysis; with more of them no conclusion is given
LEAVE_OUT = (8, 11)
MIN_EEG_CHANNELS = 4  # below this, seizure/background detectors are not considered run


NEWBORN_NOTE = {"ru": "Для новорождённых это исследовательская функция: программа находит около половины приступов.",
                "uz": "Yangi tug‘ilganlar uchun bu tadqiqot funksiyasi: dastur tutqanoqlarning yarmiga yaqinini topadi.",
                "en": "For newborns this is a research function: the program finds about half of the seizures."}


LOUD_START = 1.3      # from about here real seizures begin to be lost (docs/increment185_report.md): a warning and a second look (D236)


def _loud_start(features) -> float | None:
    """How much louder the first 30 s are than the first 5 min; None when they are not."""
    from ..layer4_detect.ml_ictal import loud_start_ratio

    times = loud_start_ratio(features.epoch_rms)
    return round(times, 1) if times >= LOUD_START else None


def _electrodes(signal: UnifiedSignal, filtered: UnifiedSignal, bad: list[str]) -> dict:
    """Increments 220, 221: what the quality map and the bad-channel check already know, in a form that reaches the physician.
    Mains noise alone is not silence: under it the 1-30 Hz signal must be nearly gone too (and not on the whole head at once)."""
    from scipy.signal import butter, sosfiltfilt

    from ..layer3_features.regional import STANDARD_1020, canonical
    from ..outputs.quality import quality_map

    q, silent = quality_map(np.asarray(signal.signal), signal.channel_names, signal.sampling_rate_hz), []
    if q is not None:
        share, fs, names = q["share"], float(filtered.sampling_rate_hz), [canonical(c) for c in filtered.channel_names]
        none = {c: share["flat"][i] + share["missing"][i] for i, c in enumerate(q["channels"])}
        mains = {c: none[c] + share["mains"][i] for i, c in enumerate(q["channels"])}
        silent = [c for c in q["channels"] if none[c] >= 0.5]
        noisy = [c for c in q["channels"] if c not in silent and mains[c] >= 0.5]
        if noisy:
            rows = [names.index(c) for c in q["channels"]]
            x = np.nan_to_num(np.asarray(filtered.signal, float)[rows])
            x = sosfiltfilt(butter(4, [1, min(30, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x, axis=1)
            w = int(2 * fs)
            size = np.median(np.ptp(x[:, :x.shape[1] // w * w].reshape(len(x), -1, w), axis=2), axis=1)
            size = dict(zip(q["channels"], size))
            silent = [c for c in q["channels"] if c in silent or (c in noisy and size[c] < 10 and size[c] < 0.5 * np.median(list(size.values())))]
    return {"silent": silent, "unreliable": len({canonical(b) for b in bad} & set(STANDARD_1020) - set(silent)), "map": q}


def _without(signal: UnifiedSignal, silent: list[str]) -> UnifiedSignal:
    from ..layer3_features.regional import canonical

    keep = [i for i, n in enumerate(signal.channel_names) if canonical(n) not in set(silent)]
    return signal.model_copy(update={"signal": np.asarray(signal.signal)[keep], "channel_names": [signal.channel_names[i] for i in keep]})


def tag_silent(result_json: dict) -> None:
    """A mark made only on silent electrodes, or by comparing with a silent one, stays but says so (increment 221)."""
    from ..contracts.events import event_channels
    from ..layer3_features.regional import HOMOLOGOUS_PAIRS, canonical

    silent = set((result_json.get("electrodes") or {}).get("silent") or [])
    if not silent:
        return
    other = {a: b for p in HOMOLOGOUS_PAIRS for a, b in (p, p[::-1])}
    for e in result_json.get("events") or []:
        ch = {canonical(c) for c in event_channels(e)}
        if ch and ch <= silent:
            e.setdefault("metadata", {})["silent_electrodes"] = "own"
        elif ch and e.get("code") in ("focal_slowing", "asymmetry") and all(other.get(c) in silent for c in ch):
            e.setdefault("metadata", {})["silent_electrodes"] = "partner"


def near(x: float, other: float) -> str:
    """Two decimals, or more when two would make different numbers look equal."""
    return next((f"{x:.{d}f}" for d in (2, 3, 4) if f"{x:.{d}f}" != f"{other:.{d}f}"), f"{x:.4f}")


def _add_reason(report, note: dict) -> None:
    """Add a sentence to the reason for a doctor's look, keeping what is already said there."""
    from ..contracts.report import Bilingual

    said = report.escalation_reason
    report.escalation_reason = Bilingual(**note) if said is None else Bilingual(
        ru=f"{said.ru} {note['ru']}", uz=f"{said.uz} {note['uz']}", en=said.en and f"{said.en} {note['en']}")


def _withhold_conclusion(report, record_score: dict | None, strong: list[str]) -> None:
    """D219: after a strong cut of the band no conclusion is given, in any output. Findings and alerts stay; the interpretations of
    the findings ("severe damage or a reversible cause") are conclusions and go too."""
    from ..contracts.report import Bilingual, Confidence

    what = {"delta_cut": ("медленнее 4 Гц", "4 Gs dan sekin", "below 4 Hz"), "beta_cut": ("выше 20 Гц", "20 Gs dan yuqori", "above 20 Hz")}
    ru, uz, en = (", ".join(what[c][i] for c in strong) for i in range(3))
    report.impression = Bilingual(
        ru=f"Заключение не выведено: прибор или выгрузка срезали часть частот ({ru}), и по такой записи оно ненадёжно. "
           "Выгрузите запись заново без фильтров; отдельные находки считайте предварительными.",
        uz=f"Xulosa chiqarilmadi: asbob yoki eksport chastotalarning bir qismini kesib tashlagan ({uz}), bunday yozuvda u ishonchsiz. "
           "Yozuvni filtrlarsiz qayta eksport qiling; alohida topilmalarga dastlabki deb qarang.",
        en=f"No conclusion is given: the device or the export has cut a part of the frequencies ({en}), and on such a recording it is "
           "unreliable. Export the recording again without filters; treat the separate findings as preliminary.")
    _drop_conclusion(report, record_score, "band_cut")
    note = (" Запись урезана прибором или выгрузкой: эта отметка может быть ложной. Тревогу не отменяйте, проверьте по кривым.",
            " Yozuv asbob yoki eksport tufayli kesilgan: bu belgi yolg‘on bo‘lishi mumkin. Signalni bekor qilmang, egri chiziqlarda tekshiring.",
            " The recording is cut by the device or the export: this mark may be false. Do not dismiss the alarm; check it on the traces.")
    report.critical_findings = [cf.model_copy(update={"text": Bilingual(ru=cf.text.ru + note[0], uz=cf.text.uz + note[1], en=cf.text.en and cf.text.en + note[2])})
                                for cf in report.critical_findings]


def _drop_conclusion(report, record_score: dict | None, why: str) -> None:
    from ..contracts.report import Confidence

    said, report.escalation_reason = report.escalation_reason, report.impression
    if said is not None:                    # what was said about the drugs, the pauses or a newborn stays
        _add_reason(report, {"ru": said.ru, "uz": said.uz, "en": said.en or ""})
    report.overall_confidence = Confidence(value=0.0, label_ru="низкая", label_uz="past")
    report.sections = [s for s in report.sections if s.key != "causal"]
    report.reasoning_trace = [t for t in report.reasoning_trace if not t.startswith("Правило ")]
    if record_score:
        record_score["withheld"] = why


def _withhold_unusable(report, record_score: dict | None, why: str) -> None:
    """Increment 177: the page gave no conclusion on such a recording, the protocol and the PDF did. The alarms stay."""
    from ..contracts.report import Bilingual

    ru, uz, en = {
        "few_channels": (f"слишком мало электродов ЭЭГ (нужно не менее {MIN_EEG_CHANNELS})", f"EEG elektrodlari juda kam (kamida {MIN_EEG_CHANNELS} kerak)",
                         f"there are too few EEG electrodes (at least {MIN_EEG_CHANNELS} are needed)"),
        "implausible_amplitude": ("амплитуда в файле неправдоподобна", "fayldagi amplituda ishonchsiz", "the amplitude in the file is implausible")}[why]
    report.impression = Bilingual(ru=f"Заключение не выведено: {ru}. Отдельные отметки считайте предварительными.",
                                  uz=f"Xulosa chiqarilmadi: {uz}. Alohida belgilarga dastlabki deb qarang.",
                                  en=f"No conclusion is given: {en}. Treat separate marks as preliminary.")
    _drop_conclusion(report, record_score, why)


def _withhold_short(report, record_score: dict | None, duration_s: float) -> None:
    """Increment 176: a few seconds of signal must not read as a normal EEG. The limit is that of the recording regulation."""
    from ..contracts.report import Bilingual
    from ..outputs.case_model import short_note

    report.impression = Bilingual(**short_note(duration_s))
    _drop_conclusion(report, record_score, "too_short")


def _band_cut(signal: UnifiedSignal) -> list[str]:
    """Signs that the device or the export has cut a part of the band. Not for newborns (their EEG is different and was not tested)
    and not for traces digitized from a picture (they are redrawn, not recorded)."""
    from ..layer1_ingest.bandwidth import band_passport
    from ..layer1_ingest.file_check import STANDARD_1020

    if signal.patient.postmenstrual_age_weeks is not None or (signal.provenance and signal.provenance.digitized):
        return []
    eeg = [i for i, c in enumerate(signal.channel_names) if c in STANDARD_1020]
    if not eeg:
        return []
    return band_passport(np.asarray(signal.signal)[eeg, :int(600 * signal.sampling_rate_hz)], signal.sampling_rate_hz)["flags"]


@dataclass
class PipelineOutput:
    signal: UnifiedSignal
    features: FeatureSet
    detection: DetectionResult
    graph: CausalGraph
    report: LLMReport
    gate: ModeGateResult
    montaged: MontagedSignal
    montage_name: str
    artifacts: ArtifactReport
    result_json: dict[str, Any] = field(default_factory=dict)

    @property
    def protocol_text(self) -> str:
        return render_protocol(self.report, self.result_json.get("sleep_staging"),  # skip note handled there
                               self.result_json.get("procedures"), self.result_json.get("serial_comparison"), self.result_json.get("lead_notes"))


class Pipeline:
    def __init__(
        self,
        config: ConfigBundle | None = None,
        provider_pref: str = "auto",
        run_ica: bool = False,          # increment 171: ICAStep excludes no component, the signal comes back unchanged
        calibration_file: str | Path | None = None,
        learned: Optional[bool] = None,
    ):
        self.cfg = config or load_configs()
        # learned ictal detector (configs/ml.yaml); learned=None follows the config
        ml_mode = self.cfg.ml.offline
        self.learned = (ml_mode is not None and ml_mode.enabled) if learned is None else bool(learned)
        self._ml_detector = None
        if self.learned:
            if ml_mode is None:
                raise ValueError("learned=True but configs/ml.yaml has no offline section")
            from ..layer4_detect.ml_ictal import MLDetectorConfig, MLIctalDetector, load_model

            self._ml_detector = MLIctalDetector(
                load_model(self.cfg.ml_model_path(ml_mode.model)),
                MLDetectorConfig(threshold=ml_mode.threshold, min_epochs=ml_mode.min_epochs,
                                 status_threshold=ml_mode.status_threshold,
                                 status_min_epochs=ml_mode.status_min_epochs, loud_start=LOUD_START),
            )
        self.provider_pref = provider_pref
        self.run_ica = run_ica
        self.norms = NormsEngine(self.cfg.norms)
        self.physiology = PhysiologyEngine(self.norms)
        from ..layer5_reasoning.record_model import load_optional

        rm = self.cfg.impression.record_model
        self.record_model = load_optional(self.cfg.ml_model_path(rm) if rm else None)
        rn = self.cfg.impression.record_model_noage
        self.record_model_noage = load_optional(self.cfg.ml_model_path(rn) if rn else None)
        self.periodic_model = None
        if self.cfg.thresholds.periodic_routine_model:
            from ..layer4_detect.ml_ictal import load_model

            self.periodic_model = load_model(self.cfg.ml_model_path(self.cfg.thresholds.periodic_routine_model))
        self.record_signal = None
        if self.cfg.impression.record_signal is not None and self.record_model is not None:
            from ..layer5_reasoning.record_signal import RecordSignalModel

            path = self.cfg.ml_model_path(self.cfg.impression.record_signal.model)
            self.record_signal = RecordSignalModel.load(path) if Path(path).exists() else None
        self.calibrator = None
        if calibration_file and Path(calibration_file).exists():
            from ..calibration.calibrator import ConfidenceCalibrator

            self.calibrator = ConfidenceCalibrator.load(calibration_file)
        # learned detector's own calibration (ictal_ml), merged unless already present
        if self.learned and ml_mode is not None and ml_mode.calibration:
            from ..calibration.calibrator import ConfidenceCalibrator

            ml_cal = ConfidenceCalibrator.load(self.cfg.ml_model_path(ml_mode.calibration))
            if self.calibrator is None:
                self.calibrator = ml_cal
            else:
                for code, ab in ml_cal.platt.items():
                    self.calibrator.platt.setdefault(code, ab)
                for code, t in ml_cal.temperatures.items():
                    self.calibrator.temperatures.setdefault(code, t)
        self._learned_arg = learned
        self._calibration_file = calibration_file
        self._neonatal_cache: dict = {}

    def _sleep_staging(self, signal: UnifiedSignal) -> dict | None:
        """Learned AASM staging (configs/sleep.yaml) for long recordings; None when
        disabled, too short, or the needed 10-20 electrodes are missing."""
        sc = self.cfg.sleep
        if not sc.enabled or not sc.model or signal.duration_s < sc.min_duration_h * 3600:
            return None
        p = signal.patient
        if p.postmenstrual_age_weeks is not None or (p.age_years is not None and p.age_years < sc.min_age_years):
            # adult-validated stagers; neonatal sleep has different states (active/quiet sleep)
            return {"skipped": True,
                    "reason": {"ru": "стадирование сна не применяется: модели проверены только у взрослых",
                               "uz": "uyqu bosqichlash qo‘llanilmaydi: modellar faqat kattalarda tekshirilgan"}}
        from ..layer4_detect.sleep_staging import MulticlassTreeModel, load_smoothing, stage_signal

        if getattr(self, "_sleep_model", None) is None:
            self._sleep_model = MulticlassTreeModel.load(self.cfg.ml_model_path(sc.model))
            self._sleep_para = (MulticlassTreeModel.load(self.cfg.ml_model_path(sc.parasagittal_model))
                                if sc.parasagittal_model else None)
            self._sleep_aasm = (MulticlassTreeModel.load(self.cfg.ml_model_path(sc.aasm_model))
                                if sc.aasm_model else None)
            self._sleep_smooth = (load_smoothing(self.cfg.ml_model_path(sc.aasm_smoothing))
                                  if sc.aasm_smoothing else None)
        out = stage_signal(signal.channel_names, signal.signal, signal.sampling_rate_hz, self._sleep_model,
                           parasagittal_fallback=sc.parasagittal_fallback,
                           parasagittal_model=self._sleep_para, aasm_model=self._sleep_aasm,
                           aasm_smoothing=self._sleep_smooth,
                           aasm_n1_logit_offset=sc.aasm_n1_logit_offset)
        if out is not None:
            out["model"] = (sc.parasagittal_model if out["derivations"] == "parasagittal" and sc.parasagittal_model
                            else sc.aasm_model if out["derivations"] == "aasm" else sc.model)
            out["provenance"] = sc.provenance
        return out

    def _neonatal_setup(self):
        """(ml_detector or None, calibrator) for neonates per configs/ml.yaml
        ``neonatal.offline`` — only consulted when ``learned`` was not forced."""
        if "offline" not in self._neonatal_cache:
            mode = self.cfg.ml.select("offline", neonate=True)
            det, cal = None, None
            if self._calibration_file and Path(self._calibration_file).exists():
                from ..calibration.calibrator import ConfidenceCalibrator

                cal = ConfidenceCalibrator.load(self._calibration_file)
            if mode is not None:
                from ..layer4_detect.ml_ictal import MLDetectorConfig, MLIctalDetector, load_model

                det = MLIctalDetector(load_model(self.cfg.ml_model_path(mode.model)),
                                      MLDetectorConfig(threshold=mode.threshold, min_epochs=mode.min_epochs,
                                                       status_threshold=mode.status_threshold,
                                                       status_min_epochs=mode.status_min_epochs))
                if mode.calibration:
                    from ..calibration.calibrator import ConfidenceCalibrator

                    ml_cal = ConfidenceCalibrator.load(self.cfg.ml_model_path(mode.calibration))
                    if cal is None:
                        cal = ml_cal
                    else:
                        for code, ab in ml_cal.platt.items():
                            cal.platt.setdefault(code, ab)
            self._neonatal_cache["offline"] = (det, cal)
        return self._neonatal_cache["offline"]

    # -- entry points ----------------------------------------------------
    def analyze_file(
        self,
        path: str | Path,
        *,
        mode: OperatingMode = OperatingMode.A_DECISION_SUPPORT,
        montage_name: str = "double_banana",
        patient: PatientInfo | None = None,
        context: ClinicalContext | None = None,
    ) -> PipelineOutput:
        signal = ingest(path, patient=patient, context=context)
        return self.analyze_signal(signal, mode=mode, montage_name=montage_name)

    def analyze_signal(
        self,
        signal: UnifiedSignal,
        *,
        mode: OperatingMode = OperatingMode.A_DECISION_SUPPORT,
        montage_name: str = "double_banana",
    ) -> PipelineOutput:
        cfg = self.cfg
        seconds = np.asarray(signal.signal).shape[1] / signal.sampling_rate_hz
        if seconds < MIN_SIGNAL_S:
            raise ValueError(f"запись слишком короткая для анализа: {seconds:.1f} с")

        # --- Layer 2: preprocess / quality / artifacts ---
        filtered = band_passed = apply_filters(signal, cfg.filters)
        electrodes = _electrodes(signal, filtered, detect_bad_channels(filtered))               # increments 220, 221: of the recording as it came
        quality = electrodes.pop("map")
        electrodes["left_out"] = LEAVE_OUT[0] <= len(electrodes["silent"]) <= LEAVE_OUT[1] and signal.patient.postmenstrual_age_weeks is None
        if electrodes["left_out"]:                                                              # increment 223
            signal = _without(signal, electrodes["silent"])
            filtered = band_passed = apply_filters(signal, cfg.filters)
        filtered.quality.per_channel_sqi = compute_sqi(filtered, mains_hz=cfg.filters.notch_hz)
        amp_flag = amplitude_flag(filtered)
        if signal.provenance and signal.provenance.digitized:   # D175: allowed in mode A with a visible warning; mode B is closed (D65)
            filtered.quality.flags.append("digitized_from_image")
        if amp_flag:  # unit/gain error in the file: amplitude criteria are unreliable
            filtered.quality.flags.append(amp_flag)
        cut = _band_cut(signal)     # increment 169: read from the recording as it came, before our own filters
        if cut:
            filtered.quality.flags.append("band_cut:" + ",".join(cut))
        bad = detect_bad_channels(filtered)
        if bad:
            filtered.quality.flags.append(f"bad_channels:{','.join(bad)}")
        artifacts = flag_artifacts(filtered, mains_hz=cfg.filters.notch_hz)
        if self.run_ica:
            filtered = ICAStep().apply(filtered)

        analysis = rereference(filtered, scheme="average")
        analysis.quality.per_channel_sqi = filtered.quality.per_channel_sqi

        signal_quality = overall_quality(
            analysis.quality.per_channel_sqi, analysis.channel_names
        )

        # --- Layer 3: features ---
        features = compute_features(analysis, cfg.filters, pdr_method=cfg.thresholds.pdr_method,
                                    pdr_posterior_dominance_min=cfg.thresholds.pdr_posterior_dominance_min)

        # --- Layer 4: detection ---
        detectors = default_detectors()
        ml_detector, calibrator = self._ml_detector, self.calibrator
        if (analysis.patient.postmenstrual_age_weeks is not None and self._learned_arg is None
                and self.cfg.ml.neonatal is not None):
            ml_detector, calibrator = self._neonatal_setup()  # neonatal routing (configs/ml.yaml)
        if ml_detector is not None:
            from ..layer4_detect.ictal import IctalRhythmDetector

            detectors = [d for d in detectors if not isinstance(d, IctalRhythmDetector)]
            detectors.append(ml_detector)
        ied_cfg = cfg.ied
        if ied_cfg.enabled and ied_cfg.model and (
                analysis.patient.postmenstrual_age_weeks is None or ied_cfg.apply_to_neonates):
            from ..layer4_detect.ied import SpikeDetector
            from ..layer4_detect.ied_ml import MLSpikeDetector

            detectors = [d for d in detectors if not isinstance(d, SpikeDetector)]
            detectors.append(MLSpikeDetector.from_path(
                cfg.ml_model_path(ied_cfg.model), ied_cfg.threshold, ied_cfg.max_events))
        if analysis.patient.postmenstrual_age_weeks is not None:
            from ..layer4_detect.neonatal import NeonatalBackgroundDetector

            detectors = detectors + [NeonatalBackgroundDetector(self.norms)]
        detection = run_detectors(analysis, features, cfg.thresholds, artifacts, detectors=detectors)
        if (ied_cfg.annotate_candidates and not ied_cfg.enabled and ied_cfg.model
                and analysis.patient.postmenstrual_age_weeks is None):
            from ..layer4_detect.ied_ml import annotate_candidates
            from ..layer4_detect.ml_ictal import load_model

            annotate_candidates(load_model(cfg.ml_model_path(ied_cfg.model)), analysis,
                                detection.events, ied_cfg.threshold,
                                recurrent_threshold=ied_cfg.recurrent_threshold)
            for e in detection.events:
                if e.code == "spike" and "learned_ied_recurrent_count" in e.metadata:
                    e.metadata["learned_ied_recurrent_min"] = ied_cfg.recurrent_min_count
        if analysis.patient.postmenstrual_age_weeks is not None:
            from ..layer4_detect.neonatal import discontinuity_abnormal_for_age

            kept = [e for e in detection.events if e.code != "burst_suppression"
                    or discontinuity_abnormal_for_age(e, self.norms, analysis.patient)]
            # ACNS ictal-interictal continuum (IIC) is defined for adults/children (ACNS 2021);
            # the neonatal terminology (ACNS 2013) does not use it: keep the pattern, drop the label
            for e in kept:
                if e.acns is not None and e.acns.iic:
                    e.acns.iic = False
                    e.metadata["iic_not_applicable_neonate"] = True
            n_drop = len(detection.events) - len(kept)
            if n_drop:
                detection.events = kept
                analysis.quality.flags.append(f"neonatal_discontinuity_age_appropriate:{n_drop}")
        # --- confidence calibration (TZ §13): calibrated confidences feed the
        #     causal graph, mode-B gate, and alarms so thresholds are reliable ---
        if calibrator is not None:
            calibrator.apply_to_detection(detection)
        mark_routine_ictal_candidates(detection, features.duration_s, analysis.patient, cfg.thresholds,
                                      setting=analysis.context.recording_setting)

        mark_routine_periodic_doubt(detection, features.duration_s, analysis.patient, cfg.thresholds,
                                    setting=analysis.context.recording_setting)

        # --- Layer 5: causal reasoning ---
        graph = build_causal_graph(
            detection, analysis.context, analysis.patient,
            cfg.rule_base, self.physiology, artifacts,
        )

        # --- periodic discharges, second detector (increments 156, 157): what is shown changes, what the record models read does not ---
        first_detection, first_graph = detection, graph
        routine = is_routine_recording(features.duration_s, cfg.thresholds, analysis.context.recording_setting)
        age = analysis.patient.age_years
        long_term = cfg.thresholds.periodic_longterm and (age is None or age >= cfg.thresholds.periodic_longterm_min_age_years)
        if self.periodic_model is not None and analysis.patient.postmenstrual_age_weeks is None and (routine or long_term):
            from ..layer4_detect.periodic_discharges import detect as detect_periodic

            try:
                found = detect_periodic(rereference(band_passed, scheme="average"), self.periodic_model, cfg.thresholds,
                                        artifacts.ecg_qrs_times_s if artifacts.ecg_present else None, features.duration_s, long=not routine)
            except Exception as exc:  # noqa: BLE001 - a broken detector must not sink the pipeline
                found = None
                detection.notes.append(f"detector periodic_discharges failed: {exc}")
            if found is not None:
                detection = replace_routine_periodic(detection, found)
                graph = build_causal_graph(detection, analysis.context, analysis.patient, cfg.rule_base, self.physiology, artifacts)

        # --- Critical findings (independent of LLM/mode) ---
        critical = scan_critical_findings(detection, neonate=analysis.patient.postmenstrual_age_weeks is not None,
                                          candidate_min_probability=cfg.thresholds.ictal_candidate_critical_min_probability)
        if critical and analysis.markers:
            from ..layer3_features.procedures import intervals, tag_markers

            tests = intervals(tag_markers(analysis.markers)[0], analysis.signal.shape[1] / analysis.sampling_rate_hz)
            critical = note_activation_tests(critical, detection, cfg.thresholds.ictal_candidate_critical_min_probability, tests)

        # --- Mode gate (B) ---
        gate = evaluate_mode_b_gate(
            mode, features, detection, graph, signal_quality,
            artifacts.artifact_fraction, cfg.thresholds,
        )
        # Too few scalp-EEG channels: detectors had (almost) nothing to analyse. "No events"
        # must then not read as a normal result (e.g. a PSG with two bipolar EEG derivations).
        from ..layer1_ingest.electrodes import is_eeg_channel

        n_eeg = sum(is_eeg_channel(n) for n in analysis.channel_names)
        limited = n_eeg < MIN_EEG_CHANNELS
        if limited:
            analysis.quality.flags.append(f"insufficient_eeg_channels:{n_eeg}<{MIN_EEG_CHANNELS}")
            gate.passed = False
            gate.reasons_ru.append(f"мало ЭЭГ-отведений ({n_eeg}): анализ приступов и фона не выполнен")
            gate.reasons_uz.append(f"EEG kanallari kam ({n_eeg}): tutqanoq va fon tahlili bajarilmadi")
        if not cfg.impression.routine_validated and analysis.patient.postmenstrual_age_weeks is None:
            # increment 17: no autonomous normal/abnormal conclusion until validated
            gate.passed = False
            gate.reasons_ru.append("заключение «норма/отклонения» на рутинной ЭЭГ не прошло проверку")
            gate.reasons_uz.append("rutin EEGda «norma/og‘ish» xulosasi tekshiruvdan o‘tmagan")
        from ..layer1_ingest.scan_check import gate_reasons

        for ru, uz in gate_reasons(bool(analysis.provenance and analysis.provenance.digitized)):
            gate.passed = False
            gate.reasons_ru.append(ru)
            gate.reasons_uz.append(uz)
        if amp_flag:
            gate.passed = False
            gate.reasons_ru.append("амплитуда ЭЭГ неправдоподобна (ошибка единиц/усиления в файле или крайнее подавление)")
            gate.reasons_uz.append("EEG amplitudasi ishonchsiz (fayldagi birlik/kuchaytirish xatosi yoki o‘ta susayish)")

        # --- Layer 6: interpretation (grounded) ---
        llm_input = build_llm_input(
            mode, analysis.patient, analysis.context, features, detection, graph, gate
        )
        provider = make_provider(self.provider_pref)
        report = provider.generate(llm_input)
        validate_grounding(report, set(llm_input.allowed_grounding_keys))
        report.critical_findings = critical  # always attached
        report.review_findings = scan_review_findings(detection, cfg.thresholds.ictal_candidate_critical_min_probability)
        if limited:
            from ..contracts.report import Bilingual

            report.escalation_reason = Bilingual(
                ru=f"В записи {n_eeg} скальповых ЭЭГ-отведений (нужно не менее {MIN_EEG_CHANNELS}): поиск "
                   "приступов, разрядов и оценка фона НЕ выполнены — отсутствие событий не означает их "
                   "отсутствия. Требуется просмотр записи врачом.",
                uz=f"Yozuvda {n_eeg} ta skalp EEG kanali bor (kamida {MIN_EEG_CHANNELS} kerak): tutqanoq, "
                   "razryadlar va fon tahlili BAJARILMADI — hodisalar yo‘qligi ularning yo‘qligini anglatmaydi. "
                   "Shifokor ko‘rigi zarur.",
            )
        if amp_flag and not limited:
            from ..contracts.report import Bilingual

            report.escalation_reason = Bilingual(
                ru=f"Амплитуда ЭЭГ в файле физиологически неправдоподобна ({amp_flag.split(':')[1]} "
                   "вместо обычных единиц–десятков мкВ): либо ошибка единиц или усиления в EDF, либо "
                   "крайне выраженное подавление активности. Амплитудные критерии (разряды, подавление, вспышки) ненадёжны — отсутствие событий "
                   "не означает их отсутствия. Требуется проверка записи врачом.",
                uz=f"Fayldagi EEG amplitudasi fiziologik jihatdan ishonchsiz ({amp_flag.split(':')[1]}): "
                   "EDF birligi yoki kuchaytirishida xato yoki faollikning o‘ta kuchli susayishi. Amplituda mezonlari ishonchsiz — "
                   "hodisalar yo‘qligi ularning yo‘qligini anglatmaydi. Shifokor tekshiruvi zarur.",
            )
        # --- montage view for plotting/localization ---
        try:
            montaged = MontageEngine(analysis).apply(cfg.montage(montage_name))
        except ValueError:
            # too few electrodes for the requested display montage (e.g. a PSG with two
            # EEG derivations): show the channels as recorded instead of failing the run
            montaged = MontageEngine(analysis).as_recorded()
            analysis.quality.flags.append(f"montage_fallback:{montage_name}->as_recorded")
            montage_name = "as_recorded"

        # --- record-level abnormality score (increment 22) ---
        from .record_summary import summarize

        summary = summarize(analysis, features, first_detection, first_graph)
        shown = summary if graph is first_graph else {
            **summary, **{k: v for k, v in summarize(analysis, features, detection, graph).items() if k in ("impression_abnormal", "pathologic_nodes")}}
        record_score = None
        # trained and validated on routine EEG only (NMT, 15-25 min): not applied to
        # long-term monitoring or neonates, where the rule-based impression stays
        if (analysis.patient.postmenstrual_age_weeks is None and self.record_model is not None
                and is_routine_recording(features.duration_s, cfg.thresholds,
                                         analysis.context.recording_setting)):
            noage = summary.get("age_years") is None and self.record_model_noage is not None
            rm = self.record_model_noage if noage else self.record_model
            p, icfg, name, age, signal_view = rm.probability(summary), cfg.impression, rm.model.meta.get("name"), summary.get("age_years"), None
            if self.record_signal is not None and age is not None and age >= cfg.impression.record_signal.min_age_years:
                from ..layer5_reasoning.record_signal import signal_features

                signal_view = signal_features(band_passed.signal, band_passed.sampling_rate_hz, band_passed.channel_names)
            reasons = rm.reasons(summary)
            if signal_view is not None:
                reasons = self.record_signal.reasons(p, signal_view, age, reasons)
                p, icfg, name = self.record_signal.probability(p, signal_view, age), icfg.for_signal_score(), self.record_signal.meta["name"]
            record_score = apply_record_score(report, shown, p, icfg, reasons=reasons, noage_model=noage)
            record_score["model"] = name
        if analysis.patient.postmenstrual_age_weeks is None and report.impression is not None:
            report.impression = _impression_with_validation(
                report.impression, cfg.impression,
                decided_by_record_model=bool(record_score and record_score.get("decides")),
                by_signal=bool(record_score and self.record_signal and record_score["model"] == self.record_signal.meta["name"]))
        if analysis.context.sedatives:      # increment 170: said in the PDF and the protocol too
            from ..outputs.case_model import SEDATION_NOTE

            _add_reason(report, SEDATION_NOTE)
        if analysis.patient.postmenstrual_age_weeks is not None:      # increment 172: outside the narrowed promise
            _add_reason(report, NEWBORN_NOTE)
        from ..layer1_ingest.base import recording_pauses
        from ..outputs.case_model import pause_note

        pauses = recording_pauses(signal.markers)
        if pauses:                                                     # increment 175: times in the PDF and the protocol
            _add_reason(report, pause_note(pauses))
        from ..outputs.case_model import electrode_note, no_signal_note, quality_notes, child_note

        sleep = self._sleep_staging(signal)
        montage = self._montage_check(analysis, sleep)
        if note := electrode_note(electrodes):
            _add_reason(report, note)
        for note in quality_notes(filtered.quality.flags, [e.code for e in detection.events] + [c.code for c in [*report.critical_findings, *report.review_findings]],
                                  bool(montage.get("suspect")), bool(analysis.context.sedatives)):
            _add_reason(report, note)
        if (age := analysis.patient.age_years) is not None and analysis.patient.postmenstrual_age_weeks is None and age < 18:
            _add_reason(report, child_note("protocol"))
        if len(electrodes["silent"]) >= 17:                            # the alarm stays, but it says that there is nothing to read here
            note = no_signal_note()
            report.critical_findings = [cf if "suppression" not in cf.code else cf.model_copy(update={"text": Bilingual(
                ru=f"{cf.text.ru} {note['ru']}", uz=f"{cf.text.uz} {note['uz']}", en=cf.text.en and f"{cf.text.en} {note['en']}")}) for cf in report.critical_findings]
        loud = _loud_start(features) if self._ml_detector is not None and analysis.patient.postmenstrual_age_weeks is None else None
        second_look = bool(loud) and len(features.epoch_rms) < self._ml_detector.cfg.loud_start_max_epochs
        if loud:                                                       # increment 185
            from ..outputs.case_model import loud_start_note

            _add_reason(report, loud_start_note(loud, second_look))
        if limited or amp_flag:
            _withhold_unusable(report, record_score, "few_channels" if limited else "implausible_amplitude")
        elif strong := [c for c in cut if c in STRONG]:
            _withhold_conclusion(report, record_score, strong)
        elif features.duration_s < MIN_DURATION_MIN * 60:
            _withhold_short(report, record_score, features.duration_s)

        result_json = build_result_json(
            analysis, features, detection, graph, report, gate, montage_name
        )
        result_json["pauses"] = pauses
        result_json["electrodes"] = electrodes
        result_json["quality_map"] = quality
        tag_silent(result_json)
        result_json["loud_start"] = loud
        result_json["loud_start_second_look"] = second_look
        result_json["record_summary"] = summary
        result_json["record_score"] = record_score
        result_json["calibration"] = {
            "applied": calibrator is not None,
            "default_temperature": calibrator.default if calibrator else 1.0,
            "per_code_temperatures": calibrator.temperatures if calibrator else {},
            "metrics": calibrator.metrics if calibrator else {},
        }
        from ..layer3_features.procedures import analyze_procedures

        procedures = analyze_procedures(analysis)
        if procedures is not None:
            result_json["procedures"] = procedures
        if sleep is not None:
            result_json["sleep_staging"] = sleep
        result_json["montage_check"] = montage
        try:  # regional (lobe / hemisphere) scalp summary, increments 73-76; never breaks the run
            from ..outputs.regional_view import build_view, regional_summary

            view = build_view(analysis.signal, list(analysis.channel_names), analysis.sampling_rate_hz, result_json,
                              age_years=analysis.patient.age_years if analysis.patient else None,
                              pma_weeks=analysis.patient.postmenstrual_age_weeks if analysis.patient else None)
            result_json["regional"] = regional_summary(view)
            if analysis.context.symptoms:  # increment 90: clinic <-> EEG correlation, decision support only
                from ..layer5_reasoning.clinico_eeg import clinico_eeg

                result_json["clinico_eeg"] = clinico_eeg(analysis.context.symptoms, view["events"], view["asymmetry_record"],
                                                         analysis.context.handedness, silent=electrodes["silent"])
        except Exception as exc:  # noqa: BLE001 - e.g. fewer than 8 standard electrodes (neonatal montage)
            result_json["regional"] = {"available": False, "reason": str(exc)}
        from ..outputs.case_model import lead_notes

        result_json["lead_notes"] = lead_notes(result_json, cfg.thresholds)      # increment 236

        return PipelineOutput(
            signal=analysis,
            features=features,
            detection=detection,
            graph=graph,
            report=report,
            gate=gate,
            montaged=montaged,
            montage_name=montage_name,
            artifacts=artifacts,
            result_json=result_json,
        )

    @staticmethod
    def _montage_check(analysis: UnifiedSignal, sleep: dict | None) -> dict:
        """Electrode-label plausibility (increment 86, D125): a warning only, for awake eyes-closed recordings."""
        try:
            from ..layer3_features import regional

            if sleep is not None and sleep.get("hypnogram"):
                return {"available": False, "suspect": None, "reason": "sleep recording"}
            return regional.montage_sanity(analysis.signal, list(analysis.channel_names), analysis.sampling_rate_hz, version=2)
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "suspect": None, "reason": str(exc)}

    # -- output helpers --------------------------------------------------
    def save_outputs(self, output: PipelineOutput, out_dir: str | Path) -> dict[str, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        paths["json"] = save_json(output.result_json, out_dir / "result.json")
        proto = out_dir / "protocol_ru_uz.txt"
        proto.write_text(output.protocol_text, encoding="utf-8")
        paths["protocol"] = proto
        try:  # events for the reader's own viewer (increment 85); never breaks the run
            from ..outputs.export_events import write_events_edf, write_events_tsv

            paths["events_tsv"] = write_events_tsv(output.result_json, out_dir / "events.tsv")
            paths["events_edf"] = write_events_edf(output.result_json, float(output.signal.duration_s or 1.0), out_dir / "events.edf")
        except Exception as exc:  # noqa: BLE001
            (out_dir / "events_export_error.txt").write_text(str(exc), encoding="utf-8")
        view = None
        (out_dir / "case.html").unlink(missing_ok=True)      # never leave a page of an earlier run
        try:
            # center the curve view on the most salient event (ictal > any), else first 30s
            window = None
            salient = output.detection.by_group("ictal") or output.detection.events
            if salient:
                ev = salient[0]
                window = (max(0.0, ev.t_start - 5.0), ev.t_start + 25.0)
            paths["curves"] = plot_montage_with_events(
                output.montaged, output.detection.events, out_dir / "curves.png",
                window_s=window,
            )
            if output.features.dsa is not None and output.features.aeeg is not None:
                paths["dsa_aeeg"] = plot_dsa_aeeg(
                    output.features.dsa, output.features.aeeg, out_dir / "dsa_aeeg.png"
                )
            if self.cfg.electrode_coords:
                paths["topomap"] = plot_band_topomaps(
                    output.features, self.cfg.electrode_coords, out_dir / "topomap.png"
                )
            if output.result_json.get("regional", {}).get("version"):
                from ..outputs.regional_view import build_view, plot_regional_static, render_html

                a = output.signal
                view = build_view(a.signal, list(a.channel_names), a.sampling_rate_hz, output.result_json,
                                  age_years=a.patient.age_years if a.patient else None, pma_weeks=a.patient.postmenstrual_age_weeks if a.patient else None)
                (out_dir / "regional_view.html").write_text(render_html(view), encoding="utf-8")
                paths["regional_view"] = out_dir / "regional_view.html"
                paths["regional_static"] = plot_regional_static(view, out_dir / "regional_static.png")
            paths["causal_graph"] = plot_causal_graph(
                output.graph, out_dir / "causal_graph.png"
            )
            if output.result_json.get("sleep_staging", {}).get("hypnogram"):
                from ..outputs.sleep_section import plot_hypnogram

                paths["hypnogram"] = plot_hypnogram(output.result_json["sleep_staging"],
                                                    out_dir / "hypnogram.png")
        except Exception as exc:  # plotting must not break the run
            (out_dir / "plot_error.txt").write_text(str(exc), encoding="utf-8")

        try:  # case page (plain-language explanation); never breaks the run
            from ..outputs import case_page

            paths["case"] = case_page.write_case(out_dir, output.result_json, view, self.cfg.thresholds)
        except Exception as exc:  # noqa: BLE001
            (out_dir / "case_error.txt").write_text(str(exc), encoding="utf-8")

        # PDF report (embeds whichever figures were produced)
        try:
            paths["pdf"] = build_pdf_report(
                output.report, output.detection, output.signal,
                output.montage_name, paths, out_dir / "report.pdf",
                sleep=(output.result_json.get("sleep_staging")
                       if output.result_json.get("sleep_staging", {}).get("hypnogram") else None),
                lead=output.result_json.get("lead_notes"),
            )
        except Exception as exc:  # report generation must not break the run
            (out_dir / "pdf_error.txt").write_text(str(exc), encoding="utf-8")
        return paths
