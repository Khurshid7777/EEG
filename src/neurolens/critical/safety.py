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


N_PLACES = 5


def _probability(e: Event) -> float:
    return next((float(ev.value) for ev in e.evidence if ev.feature == "ml_probability"), float(e.confidence))


def _split_candidates(detection: DetectionResult, min_probability: float | None) -> tuple[list[Event], list[Event]]:
    """Learned seizure events on routine EEG: (critical, only to be looked at). Those found only by the second look after a
    loud beginning (increment 186) are never critical."""
    found = [e for e in detection.by_group("ictal") if e.metadata.get("review_candidate")]
    red = [not e.metadata.get("loud_start") and (min_probability is None or _probability(e) >= min_probability) for e in found]
    return [e for e, r in zip(found, red) if r], [e for e, r in zip(found, red) if not r]


def _places(events: list[Event]) -> str:
    """Start times (min:s) of the most probable events first."""
    best = sorted(events, key=lambda e: (-_probability(e), e.t_start))[:N_PLACES]
    return ", ".join(f"{int(e.t_start) // 60}:{int(e.t_start) % 60:02d}" for e in best)


def _starts(events: list[Event]) -> tuple[str, str, str]:
    """``_places`` with its unit in Russian, Uzbek and English; with hours in a long-term recording (increment 157)."""
    if all(e.t_start < 3600 for e in events):
        p = _places(events)
        return f"мин:с: {p}", f"daq:s: {p}", f"min:s: {p}"
    p = ", ".join(f"{(t := int(e.t_start)) // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"
                  for e in sorted(events, key=lambda e: (-_probability(e), e.t_start))[:N_PLACES])
    return f"ч:мин:с: {p}", f"soat:daq:s: {p}", f"h:min:s: {p}"


def scan_review_findings(detection: DetectionResult, candidate_min_probability: float | None = None) -> list[CriticalFinding]:
    """Not critical, but always shown next to the critical findings. Increment 154: seizure candidates below the critical
    probability (most real seizures of the test sets fall here). Increment 155: doubtful periodic patterns."""
    out = [_periodic_review(e) for e in detection.events
           if e.metadata.get("periodic_doubt") in ("heartbeat", "brief") and e.acns and e.acns.iic]
    unsure = [e for e in detection.events if e.metadata.get("periodic_doubt") == "unsure"]
    if unsure:                                                # increment 156
        n, (p_ru, p_uz, p_en) = len(unsure), _starts(unsure)
        out.append(CriticalFinding(
            code="periodic_review",
            text=Bilingual(
                ru=(f"Волны похожей формы повторяются через равное время ({n}; начало, {p_ru}). Отметка слабая: такое бывает "
                    "и на нормальных записях. Посмотрите, разряды это или помехи."),
                uz=(f"O‘xshash shakldagi to‘lqinlar teng vaqt oralig‘ida takrorlanadi ({n}; boshlanishi, {p_uz}). Belgi zaif: bu "
                    "normal yozuvlarda ham uchraydi. Razryadlarmi yoki xalaqitmi, ko‘rib chiqing."),
                en=(f"Waves of a similar shape repeat at equal intervals ({n}; start, {p_en}). The mark is weak: this also happens "
                    "in normal recordings. Check whether these are discharges or interference.")),
            grounding_refs=sorted({e.code for e in unsure})))
    if no_ecg := [e for e in detection.events if e.metadata.get("periodic_doubt") == "no_ecg"]:
        out.append(_pulse_without_ecg(no_ecg))
    weak = _split_candidates(detection, candidate_min_probability)[1]
    if not weak:
        return _merge_by_code(out)
    places, n = _places(weak), len(weak)
    return [CriticalFinding(
        code="seizure_review",
        text=Bilingual(
            ru=(f"Места, похожие на приступ ({n}). Начните с самых вероятных (мин:с): {places}. Модель на рутинной ЭЭГ "
                "часто ошибается: такая отметка есть и на большинстве нормальных записей. Но «не критично» не значит «приступа нет»."),
            uz=(f"Tutqanoqqa o‘xshash joylar ({n}). Ehtimoli eng yuqorilaridan boshlang (daq:s): {places}. Rutin EEGda model "
                "ko‘p xato qiladi: bunday belgi normal yozuvlarning ko‘pchiligida ham bor. Lekin «kritik emas» — «tutqanoq yo‘q» degani emas."),
            en=(f"Places that look like a seizure ({n}). Start with the most probable (min:s): {places}. The model is often "
                "wrong on routine EEG: most normal recordings also get such a mark. But “not critical” does not mean “no seizure”."),
        ),
        grounding_refs=sorted({e.code for e in weak}),
    )] + _merge_by_code(out)


def _pulse_without_ecg(events: list[Event]) -> CriticalFinding:
    """Increment 160: steady waves were subtracted as the pulse, there is no readable ECG channel, and they look like discharges."""
    f = max(events, key=lambda e: e.t_end - e.t_start).acns.frequency_hz
    n, (p_ru, p_uz, p_en), bpm = len(events), _starts(events), round(f * 60)
    return CriticalFinding(code="periodic_review", grounding_refs=sorted({e.code for e in events}), text=Bilingual(
        ru=(f"Волны похожей формы повторяются ровно, около {bpm} в минуту ({n}; начало, {p_ru}). Программа приняла их за пульс, но "
            "читаемого канала ЭКГ нет, и проверить это нельзя. Сравните с пульсом пациента: если частота другая, это могут быть "
            "периодические разряды."),
        uz=(f"O‘xshash shakldagi to‘lqinlar bir tekis takrorlanadi, daqiqasiga taxminan {bpm} ({n}; boshlanishi, {p_uz}). Dastur ularni "
            "puls deb oldi, lekin o‘qiladigan EKG kanali yo‘q va buni tekshirib bo‘lmaydi. Bemorning pulsi bilan solishtiring: chastota "
            "boshqa bo‘lsa, bu davriy razryadlar bo‘lishi mumkin."),
        en=(f"Waves of a similar shape repeat steadily, about {bpm} per minute ({n}; start, {p_en}). The program took them for the pulse, "
            "but there is no readable ECG channel to check this. Compare with the patient's pulse: if the rate differs, these may be "
            "periodic discharges.")))


def _periodic_review(e: Event) -> CriticalFinding:
    if e.metadata["periodic_doubt"] == "heartbeat":
        f = e.acns.frequency_hz
        text = Bilingual(
            ru=f"Ритмичные узкие волны, {f} в секунду: похоже на удары сердца, а не на периодические разряды. Сверьте с ЭКГ.",
            uz=(f"Ritmik tor to‘lqinlar, sekundiga {f}: davriy razryadlarga emas, yurak urishiga o‘xshaydi. "
                "EKG bilan solishtiring."),
            en=f"Rhythmic narrow waves, {f} per second: they look like heartbeats, not periodic discharges. Compare with the ECG.")
    else:
        s = f"{e.metadata['longest_run_s']:.0f}"
        text = Bilingual(
            ru=(f"Короткие серии острых волн, самая длинная {s} с. Для периодических разрядов нужно 10 с подряд; "
                "проверьте, не продолжаются ли они."),
            uz=(f"O‘tkir to‘lqinlarning qisqa seriyalari, eng uzuni {s} s. Davriy razryadlar uchun ketma-ket 10 s kerak; "
                "ular davom etmayaptimi, tekshiring."),
            en=(f"Short runs of sharp waves, the longest {s} s. Periodic discharges need 10 s without a break; "
                "check whether the runs go on."))
    return CriticalFinding(code="periodic_review", text=text, grounding_refs=[e.code])


SIDES = {"left": ("слева", "chapda", "on the left"), "right": ("справа", "o‘ngda", "on the right"),
          "generalized": ("по всей голове", "butun boshda", "over the whole head"),
          "bilateral_independent": ("с двух сторон, независимо", "ikki tomonda, mustaqil", "on both sides, independently")}


def _periodic_discharges(events: list[Event]) -> CriticalFinding:
    """Increment 156: urgent at any rate: periodic discharges mean an acute lesion or a high risk of seizures."""
    e = max(events, key=lambda e: e.confidence)
    (ru, uz, en), hz = SIDES[e.localization.lateralization], e.acns.frequency_hz
    n, (p_ru, p_uz, p_en), iic = len(events), _starts(events), any(q.acns.iic for q in events)
    return CriticalFinding(code="periodic_discharges", grounding_refs=sorted({q.code for q in events}), text=Bilingual(
        ru=(f"Похоже на периодические разряды {ru}, около {hz} в секунду ({n}; начало, {p_ru}). Так бывает при остром поражении "
            "мозга и высоком риске приступов: запись нужно посмотреть срочно."
            + (" При такой частоте рисунок стоит на границе с приступом." if iic else "")),
        uz=(f"Davriy razryadlarga o‘xshaydi: {uz}, sekundiga taxminan {hz} ({n}; boshlanishi, {p_uz}). Bunday holat miyaning o‘tkir "
            "shikastlanishida va tutqanoq xavfi yuqori bo‘lganda uchraydi: yozuvni zudlik bilan ko‘rib chiqish kerak."
            + (" Bunday chastotada naqsh tutqanoq chegarasida turadi." if iic else "")),
        en=(f"Looks like periodic discharges {en}, about {hz} per second ({n}; start, {p_en}). This happens with acute brain injury "
            "and a high risk of seizures: the recording needs urgent review."
            + (" At this rate the pattern is on the border with a seizure." if iic else ""))))


HV_AFTER_S = 60.0          # slow waves of deep breathing fade within about a minute


def note_activation_tests(findings: list[CriticalFinding], detection: DetectionResult, candidate_min_probability: float | None,
                          tests: dict) -> list[CriticalFinding]:
    """Increment 204: say which red seizure candidates fall on deep breathing or flashes marked in the recording. A fact for the
    reader, both ways: such tests slow a healthy EEG and also provoke seizures. The level of the mark never changes.
    ``tests``: ``layer3_features.procedures.intervals``."""
    red = _split_candidates(detection, candidate_min_probability)[0]
    on = lambda segs, after: [e for e in red if any(e.t_start < b + after and e.t_end > a for a, b, *_ in segs)]  # noqa: E731
    ru = uz = en = ""
    if hv := on(tests.get("hv", []), HV_AFTER_S):
        p = _places(hv)
        ru += f" Место {p} приходится на пробу с глубоким дыханием или минуту после неё: медленные волны тогда бывают и у здоровых, но эта проба может и вызвать приступ."
        uz += f" {p} chuqur nafas sinamasiga yoki undan keyingi daqiqaga to‘g‘ri keladi: bunda sekin to‘lqinlar sog‘lomlarda ham bo‘ladi, lekin bu sinama tutqanoqni qo‘zg‘atishi ham mumkin."
        en += f" {p} falls on deep breathing or the minute after it: slow waves are then common in healthy people, but this test can also provoke a seizure."
    if light := on(tests.get("photic", []), 0.0):
        p = _places(light)
        ru += f" Место {p} приходится на пробу со вспышками света: мозг может отвечать в их ритме, но вспышки могут и вызвать приступ."
        uz += f" {p} yorug‘lik chaqnashlari sinamasiga to‘g‘ri keladi: miya ularning ritmida javob berishi mumkin, lekin chaqnashlar tutqanoqni qo‘zg‘atishi ham mumkin."
        en += f" {p} falls on the test with flashes of light: the brain may answer in their rhythm, but flashes can also provoke a seizure."
    if not ru:
        return findings
    add = lambda f: f.model_copy(update={"text": Bilingual(ru=f.text.ru + ru, uz=f.text.uz + uz, en=f.text.en and f.text.en + en)})  # noqa: E731
    return [add(f) if f.code == "seizure_candidate" else f for f in findings]


def scan_critical_findings(detection: DetectionResult, neonate: bool = False,
                           candidate_min_probability: float | None = None) -> list[CriticalFinding]:
    findings: list[CriticalFinding] = []
    # increment 20: learned seizure events on routine EEG are review candidates - still
    # surfaced (must not miss), but not as "seizure activity registered"
    # increments 63, 154: those below the given probability go to scan_review_findings
    candidates, weak = _split_candidates(detection, candidate_min_probability)
    below = len(weak)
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
                        f"~{longest:.0f} с; начало, мин:с: {_places(candidates)}): модель приступов проверена только на длительном "
                        "мониторинге, на рутинной ЭЭГ не подтверждена — требуется просмотр врачом."
                        + (f" Ещё {below} (вероятность меньше) — в отметке «посмотреть»." if below else "")),
                    uz=(f"Tutqanoq faolligiga nomzodlar ({len(candidates)}, eng uzuni ~{longest:.0f} s; boshlanishi, daq:s: {_places(candidates)}): "
                        "tutqanoq modeli faqat uzoq monitoringda tekshirilgan, rutin EEGda "
                        "tasdiqlanmagan — shifokor ko‘rigi zarur."
                        + (f" Yana {below} ta ehtimoli pastroq hodisa — «ko‘rib chiqing» belgisida." if below else "")),
                    en=(f"Candidate seizure activity ({len(candidates)}, longest ~{longest:.0f} s; start, min:s: {_places(candidates)}): the seizure model "
                        "was checked only on long-term monitoring and is not confirmed on routine EEG; physician review "
                        "is required."
                        + (f" Another {below} events of lower probability are in the “review” mark." if below else "")),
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
    shapes = [e for e in detection.events if e.metadata.get("detector") == "repeating_shape"]      # increment 156
    if sure := [e for e in shapes if not e.metadata.get("periodic_doubt")]:
        findings.append(_periodic_discharges(sure))
    for code in ("lpds", "gpds", "bipds", "lrda"):
        for ev in (e for e in detection.events if e.code == code and not any(e is s for s in shapes)):
            iic = bool(ev.acns and ev.acns.iic)
            freq = ev.acns.frequency_hz if ev.acns else None
            plus = ",".join(ev.acns.plus_features) if ev.acns else ""
            modifiers = []
            if freq is not None:
                modifiers.append(f"{freq} Гц")
            if plus:
                modifiers.append(plus)
            mod_str = f" ({'; '.join(modifiers)})" if modifiers else ""
            if not iic or ev.metadata.get("periodic_doubt"):      # increment 155: see scan_review_findings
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
