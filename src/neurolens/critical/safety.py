"""Critical 'must not miss' findings (TZ §10).

These are surfaced always, in every report, regardless of operating mode or
what the LLM says. Sensitivity is prioritized; each finding carries the
grounding (event codes) that triggered it. Electrocerebral silence is NOT
auto-asserted (brain-death context is out of scope) — severe suppression is
flagged as a finding requiring technical review instead.
"""

from __future__ import annotations

from ..contracts.events import DetectionResult, Event
from ..contracts.report import Bilingual, CriticalFinding

from ..layer4_detect.status_criteria import status_epilepticus, status_intervals


def scan_critical_findings(detection: DetectionResult, neonate: bool = False,
                           candidate_min_probability: float | None = None) -> list[CriticalFinding]:
    findings: list[CriticalFinding] = []
    # increment 20: learned seizure events on routine EEG are review candidates - still
    # surfaced (must not miss), but not as "seizure activity registered"
    candidates = [e for e in detection.by_group("ictal") if e.metadata.get("review_candidate")]
    below = 0
    if candidate_min_probability is not None:   # increment 63 (off by default): low-probability candidates stay in the event list only
        def _prob(e):
            for ev in e.evidence:
                if ev.feature == "ml_probability":
                    return float(ev.value)
            return float(e.confidence)

        kept = [e for e in candidates if _prob(e) >= candidate_min_probability]
        below, candidates = len(candidates) - len(kept), kept
    ictal = [e for e in detection.by_group("ictal") if not e.metadata.get("review_candidate")]
    strict, every = status_intervals(ictal)
    ese = status_epilepticus(strict, neonate)
    ese_candidates = status_epilepticus(every, neonate)
    if not ese["suspected"] and ese_candidates["suspected"]:
        # increment 46 (rule T): the criteria are met only by accumulating low-confidence
        # learned events (about 1 in 12 is a seizure at the offline operating point)
        findings.append(
            CriticalFinding(
                code="status_criteria_by_candidates",
                text=Bilingual(
                    ru=(f"Суммарная длительность событий-кандидатов в приступ достигает критериев "
                        f"статуса ACNS (до {ese_candidates['max_seizure_s_per_hour'] / 60:.0f} мин за 60 мин, "
                        f"самое длинное ~{ese_candidates['longest_s']:.0f} с), но события низкой "
                        "уверенности, среди них много ложных — просмотрите запись на эпилептический статус."),
                    uz=(f"Tutqanoqqa nomzod hodisalarning umumiy davomiyligi ACNS status mezonlariga yetadi "
                        f"(60 daqiqada {ese_candidates['max_seizure_s_per_hour'] / 60:.0f} daqiqagacha, eng uzuni "
                        f"~{ese_candidates['longest_s']:.0f} s), lekin hodisalar ishonchi past, ko‘plari "
                        "yolg‘on — yozuvni epileptik statusga ko‘rib chiqing."),
                    en=(f"The total duration of candidate seizure events reaches the ACNS criteria for status "
                        f"(up to {ese_candidates['max_seizure_s_per_hour'] / 60:.0f} min within 60 min, longest "
                        f"~{ese_candidates['longest_s']:.0f} s), but the events have low confidence and many of them "
                        "are false; review the recording for status epilepticus."),
                ),
                grounding_refs=sorted({e.code for e in ictal}),
            )
        )
    if candidates:
        longest = max(e.duration_s for e in candidates)
        findings.append(
            CriticalFinding(
                code="seizure_candidate",
                text=Bilingual(
                    ru=(f"Кандидаты в судорожную активность ({len(candidates)}, самый длинный "
                        f"~{longest:.0f} с): модель приступов проверена только на длительном "
                        "мониторинге, на рутинной ЭЭГ не подтверждена — требуется просмотр врачом."
                        + (f" Ещё {below} событий с меньшей вероятностью — в списке событий." if below else "")),
                    uz=(f"Tutqanoq faolligiga nomzodlar ({len(candidates)}, eng uzuni ~{longest:.0f} s): "
                        "tutqanoq modeli faqat uzoq monitoringda tekshirilgan, rutin EEGda "
                        "tasdiqlanmagan — shifokor ko‘rigi zarur."
                        + (f" Yana {below} ta ehtimoli pastroq hodisa — hodisalar ro‘yxatida." if below else "")),
                    en=(f"Candidate seizure activity ({len(candidates)}, longest ~{longest:.0f} s): the seizure model "
                        "was checked only on long-term monitoring and is not confirmed on routine EEG; physician review "
                        "is required."
                        + (f" Another {below} events of lower probability are in the event list." if below else "")),
                ),
                grounding_refs=sorted({e.code for e in candidates}),
            )
        )

    # longest first, so a merged finding's text states the longest duration
    for ev in sorted(ictal, key=lambda e: -e.duration_s):
        dur = ev.duration_s
        if ese["suspected"]:
            findings.append(
                CriticalFinding(
                    code="status_epilepticus_suspected",
                    text=Bilingual(
                        ru=(
                            f"Критерии электрографического эпилептического статуса (ACNS): самый "
                            f"длинный приступ ~{ese['longest_s']:.0f} с, до {ese['max_seizure_s_per_hour'] / 60:.0f} мин "
                            "приступов за 60 мин — рассмотреть эпилептический статус (в т.ч. "
                            "бессудорожный). Требуется немедленная верификация врачом."
                        ),
                        uz=(
                            f"Elektrografik epileptik status mezonlari (ACNS): eng uzun tutqanoq "
                            f"~{ese['longest_s']:.0f} s, 60 daqiqada {ese['max_seizure_s_per_hour'] / 60:.0f} daqiqagacha "
                            "tutqanoq — epileptik status (jumladan, tutqanoqsiz) ko‘rib chiqilsin. "
                            "Zudlik bilan shifokor tekshiruvi zarur."
                        ),
                        en=(
                            f"Criteria for electrographic status epilepticus (ACNS): longest seizure "
                            f"~{ese['longest_s']:.0f} s, up to {ese['max_seizure_s_per_hour'] / 60:.0f} min of seizures "
                            "within 60 min; consider status epilepticus (including nonconvulsive). "
                            "Immediate verification by a physician is required."
                        ),
                    ),
                    grounding_refs=[ev.code],
                )
            )
        else:
            findings.append(
                CriticalFinding(
                    code="ongoing_seizure",
                    text=Bilingual(
                        ru=f"Зарегистрирована судорожная активность (~{dur:.0f} с). Клиническая корреляция.",
                        uz=f"Tutqanoq faolligi qayd etildi (~{dur:.0f} s). Klinik korrelyatsiya.",
                        en=f"Seizure activity recorded (~{dur:.0f} s). Clinical correlation.",
                    ),
                    grounding_refs=[ev.code],
                )
            )

    for ev in detection.by_group("suppression"):
        findings.append(
            CriticalFinding(
                code="burst_suppression",
                text=Bilingual(
                    ru=(
                        "Паттерн «вспышка-подавление»/выраженная супрессия — тяжёлое "
                        "повреждение против глубокой седации/гипотермии; требует "
                        "срочной клинико-контекстной оценки."
                    ),
                    uz=(
                        "“Portlash-bostirish”/ifodalangan supressiya — og‘ir shikast "
                        "yoki chuqur sedatsiya/gipotermiya; shoshilinch klinik-kontekst "
                        "baholash zarur."
                    ),
                    en=(
                        "Burst-suppression pattern/marked suppression: severe injury versus deep "
                        "sedation/hypothermia; requires urgent assessment in the clinical context."
                    ),
                ),
                grounding_refs=[ev.code],
            )
        )

    # IIC / periodic patterns requiring attention (TZ §10) — flagged critical only
    # when on the ictal-interictal continuum (frequency 1.5-2.5 Hz or +F).
    for code in ("lpds", "gpds", "bipds", "lrda"):
        for ev in (e for e in detection.events if e.code == code):
            iic = bool(ev.acns and ev.acns.iic)
            freq = ev.acns.frequency_hz if ev.acns else None
            plus = ",".join(ev.acns.plus_features) if ev.acns else ""
            modifiers = []
            if freq is not None:
                modifiers.append(f"{freq} Гц")
            if plus:
                modifiers.append(plus)
            mod_str = f" ({'; '.join(modifiers)})" if modifiers else ""
            if not iic:
                continue
            findings.append(
                CriticalFinding(
                    code=f"iic_{code}",
                    text=Bilingual(
                        ru=(f"Паттерн {code.upper()}{mod_str} на иктально-интериктальном "
                            "континууме — требует внимания и клинической корреляции."),
                        uz=(f"{code.upper()}{mod_str} patterni iktal-interiktal kontinuumda — "
                            "e’tibor va klinik korrelyatsiya talab qiladi."),
                        en=(f"{code.upper()}{mod_str.replace('Гц', 'Hz')} pattern on the ictal-interictal continuum: "
                            "requires attention and clinical correlation."),
                    ),
                    grounding_refs=[ev.code],
                )
            )

    # High seizure burden (TZ §7.3) — a strong cEEG signal even below status.
    sb = detection.seizure_burden
    if (sb and sb.n_seizures >= 2 and sb.seizure_fraction >= 0.1 and not sb.status_epilepticus_suspected
            and not sb.status_criteria_by_candidates):
        findings.append(
            CriticalFinding(
                code="high_seizure_burden",
                text=Bilingual(
                    ru=(f"Высокая судорожная нагрузка: {sb.n_seizures} эпизодов, "
                        f"{sb.seizure_fraction*100:.0f}% записи, {sb.seizures_per_hour:.1f}/час."),
                    uz=(f"Yuqori tutqanoq yuki: {sb.n_seizures} epizod, "
                        f"yozuvning {sb.seizure_fraction*100:.0f}%, {sb.seizures_per_hour:.1f}/soat."),
                    en=(f"High seizure burden: {sb.n_seizures} episodes, "
                        f"{sb.seizure_fraction*100:.0f}% of the recording, {sb.seizures_per_hour:.1f}/hour."),
                ),
                grounding_refs=sorted({e.code for e in ictal}) or ["ictal_rhythm"],
            )
        )

    return _merge_by_code(findings)


def _merge_by_code(findings: list[CriticalFinding]) -> list[CriticalFinding]:
    """One finding per code (several events of one kind are one alarm for the
    clinician), citing every contributing event; "ongoing seizure" is implied by
    a status-epilepticus finding and is then dropped."""
    merged: dict[str, CriticalFinding] = {}
    for f in findings:
        if f.code in merged:
            refs = sorted(set(merged[f.code].grounding_refs) | set(f.grounding_refs))
            merged[f.code] = merged[f.code].model_copy(update={"grounding_refs": refs})
        else:
            merged[f.code] = f
    if "status_epilepticus_suspected" in merged:
        merged.pop("ongoing_seizure", None)
    return list(merged.values())
