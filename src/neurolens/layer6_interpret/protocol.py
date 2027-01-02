"""Render an :class:`LLMReport` to a human-readable RU+UZ protocol (TZ §9, §11.2)."""

from __future__ import annotations

from ..contracts.report import LLMReport

_SECTION_TITLES = {
    "background": ("Фон", "Fon"),
    "epileptiform": ("Эпилептиформные изменения", "Epileptiform o‘zgarishlar"),
    "ictal_acns": ("Судороги / паттерны ACNS / ИИК", "Tutqanoq / ACNS patternlari / IIK"),
    "causal": ("Причинно-следственный анализ", "Sabab-oqibat tahlili"),
    "next_step": ("Следующий шаг", "Keyingi qadam"),
}


def render_protocol(report: LLMReport, sleep: dict | None = None, procedures: dict | None = None,
                    serial: dict | None = None, lead: dict | None = None) -> str:
    """``sleep``: ``result_json["sleep_staging"]`` when the recording was staged;
    ``procedures``: ``result_json["procedures"]`` when the recording has markers;
    ``serial``: ``result_json["serial_comparison"]`` when a prior EEG was given;
    ``lead``: ``case_model.lead_notes``, the warnings of the case page (increment 236)."""
    from ..outputs.case_model import unsaid

    lead = lead or {}

    def say(notes, pad="   "):
        for n in notes:
            lines.append(f"{pad}RU: {n['ru']}")
            lines.append(f"{pad}UZ: {n['uz']}")

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("ПРОТОКОЛ ЭЭГ / EEG BAYONNOMASI — NeuroLens")
    lines.append(f"Режим / Rejim: {report.mode.value}   Провайдер / Provayder: {report.provider}")
    lines.append("=" * 72)

    if lead.get("first"):
        lines.append("")
        lines.append("‼ ВАЖНО / MUHIM")
        say(lead["first"])
    state = unsaid(lead.get("state") or [], report.escalation_reason)
    half = [n for n in state if n in (lead.get("half") or [])]
    if report.escalation_reason or state:
        lines.append("")
        lines.append("⚠ ТРЕБУЕТСЯ ПРОСМОТР ВРАЧА / SHIFOKOR KO‘RIGI ZARUR")
        say(half)
        if report.escalation_reason:
            say([{"ru": report.escalation_reason.ru, "uz": report.escalation_reason.uz}])
        say([n for n in state if n not in half] + (lead.get("side") or []))

    # critical findings first (hard safety)
    if report.critical_findings:
        lines.append("")
        lines.append("‼ КРИТИЧЕСКИЕ НАХОДКИ / KRITIK TOPILMALAR:")
        for cf in report.critical_findings:
            lines.append(f"  • [{cf.code}]")
            lines.append(f"    RU: {cf.text.ru}")
            lines.append(f"    UZ: {cf.text.uz}")

    if report.review_findings:
        lines.append("")
        lines.append("△ ПОСМОТРЕТЬ (НЕ КРИТИЧНО) / KO‘RIB CHIQING (KRITIK EMAS):")
        for f in report.review_findings:
            lines.append(f"  • RU: {f.text.ru}")
            lines.append(f"    UZ: {f.text.uz}")
        say(lead.get("review") or [], "    ")
    if lead.get("calm"):
        lines.append("")
        say(lead["calm"])

    # grouped sections in canonical order
    order = ["background", "epileptiform", "ictal_acns", "causal", "next_step"]
    for key in order:
        secs = [s for s in report.sections if s.key == key]
        if not secs:
            continue
        title_ru, title_uz = _SECTION_TITLES.get(key, (key, key))
        lines.append("")
        lines.append(f"— {title_ru} / {title_uz} —")
        for s in secs:
            lines.append(f"  RU: {s.text.ru}")
            lines.append(f"  UZ: {s.text.uz}")
            if s.grounding_refs:
                lines.append(f"     [обоснование/grounding: {', '.join(s.grounding_refs)}]")

    if sleep and sleep.get("skipped"):
        lines.append("")
        lines.append("— Сон / Uyqu —")
        lines.append(f"  RU: {sleep['reason']['ru']}")
        lines.append(f"  UZ: {sleep['reason']['uz']}")
    elif sleep:
        from ..outputs.sleep_section import sleep_text

        txt = sleep_text(sleep)
        lines.append("")
        lines.append("— Сон / Uyqu —")
        lines.append(f"  RU: {txt.ru}")
        lines.append(f"  UZ: {txt.uz}")

    from ..layer3_features.procedures import procedures_text

    ptxt = procedures_text(procedures)
    if ptxt is not None:
        lines.append("")
        lines.append("— Функциональные пробы / Funksional sinamalar —")
        lines.append(f"  RU: {ptxt.ru}")
        lines.append(f"  UZ: {ptxt.uz}")

    if serial:
        from ..pipeline.serial import compare_text

        stxt = compare_text(serial)
        lines.append("")
        lines.append("— Сравнение с прошлой ЭЭГ / Oldingi EEG bilan taqqoslash —")
        lines.append(f"  RU: {stxt.ru}")
        lines.append(f"  UZ: {stxt.uz}")

    lines.append("")
    lines.append("— Заключение / Xulosa —")
    say(lead.get("half") or [], "  ")
    lines.append(f"  RU: {report.impression.ru}")
    lines.append(f"  UZ: {report.impression.uz}")
    c = report.overall_confidence
    if c.value > 0:                                     # increment 221: it was read as the trust in the conclusion
        lines.append(f"  Наибольшая оценка одной находки: {c.value}. Это не вероятность того, что заключение верно.")
        lines.append(f"  Bitta topilmaning eng yuqori bahosi: {c.value}. Bu xulosaning to‘g‘ri bo‘lish ehtimoli emas.")

    if report.reasoning_trace:
        lines.append("")
        lines.append("— Цепочка рассуждений / Fikrlash zanjiri —")
        for i, step in enumerate(report.reasoning_trace, 1):
            lines.append(f"  {i}. {step}")

    lines.append("")
    lines.append("-" * 72)
    lines.append(f"⚕ {report.disclaimer_ru}")
    lines.append(f"⚕ {report.disclaimer_uz}")
    lines.append("-" * 72)
    return "\n".join(lines)
