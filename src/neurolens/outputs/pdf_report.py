"""PDF report assembly (TZ §11.7).

Combines the summary, key curves (montage / DSA / aEEG), topomaps, the causal
graph, and the RU/UZ conclusion + disclaimer into one PDF. A Unicode font
(DejaVu Sans) is registered so Cyrillic renders correctly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ..contracts.events import DetectionResult
from ..contracts.report import LLMReport
from ..contracts.signal import UnifiedSignal

_FONT = "NLSans"
_FONT_B = "NLSans-Bold"


def _register_fonts() -> None:
    if _FONT in pdfmetrics.getRegisteredFontNames():
        return
    from matplotlib import font_manager as fm

    reg = fm.findfont("DejaVu Sans")
    bold = fm.findfont("DejaVu Sans:bold")
    pdfmetrics.registerFont(TTFont(_FONT, reg))
    pdfmetrics.registerFont(TTFont(_FONT_B, bold))


def _styles():
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontName=_FONT, fontSize=8.5, leading=11)
    h = ParagraphStyle("h", parent=ss["Heading2"], fontName=_FONT_B, fontSize=12, spaceAfter=4)
    title = ParagraphStyle("title", parent=ss["Title"], fontName=_FONT_B, fontSize=16)
    crit = ParagraphStyle("crit", parent=body, textColor=colors.HexColor("#b00020"), fontName=_FONT_B)
    review = ParagraphStyle("review", parent=body, textColor=colors.HexColor("#7a5200"))
    small = ParagraphStyle("small", parent=body, fontSize=7, textColor=colors.grey)
    return {"body": body, "h": h, "title": title, "crit": crit, "review": review, "small": small}


def _img(path: str | Path, max_w: float = 17 * cm, max_h: float = 23 * cm):
    """Image scaled to fit the A4 frame in both dimensions (a tall causal graph of a
    long recording overflowed the page and aborted the whole PDF)."""
    path = Path(path)
    if not path.exists():
        return None
    w, hgt = ImageReader(str(path)).getSize()
    scale = min(max_w / w, max_h / hgt, 1.0)
    return Image(str(path), width=w * scale, height=hgt * scale)


DETAILS = "Подробности"
UZ_NEXT = "Ogohlantirishlarning o‘zbekcha matni keyingi varaqda."
_MARGINS = {"leftMargin": 1.6 * cm, "rightMargin": 1.6 * cm, "topMargin": 1.4 * cm, "bottomMargin": 1.4 * cm}


def _verdict(report: LLMReport):
    from .case_model import _split_verdict

    return _split_verdict(report.impression.model_dump())


def _rest_of_reason(report: LLMReport, notes: list[dict]) -> dict | None:
    """What the reason for a doctor's look says beyond the warnings and the conclusion that have lines of their own."""
    if not report.escalation_reason:
        return None
    left = {}
    for g in ("ru", "uz"):
        text = getattr(report.escalation_reason, g)
        for known in [getattr(report.impression, g), *(n[g] for n in notes)]:
            text = text.replace(known, " ")
        left[g] = " ".join(text.split())
    return left if left["ru"] else None


def _state_lines(report: LLMReport, lead: Mapping) -> list[dict]:
    state = lead.get("state") or []
    rest = _rest_of_reason(report, state)
    return [*state, *([rest] if rest else []), *(lead.get("side") or [])]


def first_sheet(report: LLMReport, signal: UnifiedSignal, lead: dict, st: dict, uz_next: bool = False) -> list:
    """Increment 237: everything a doctor needs first on one page: the warnings whole, a line each, and the conclusion.
    ``uz_next``: the Uzbek of the warnings about the recording stands on the next sheet."""
    from .case_dictionary import ui_texts

    story: list = []
    # smaller gaps, not smaller letters: the signature has to stay on this page
    st = {**st, "h": ParagraphStyle("h1", parent=st["h"], spaceBefore=6, spaceAfter=3), "title": ParagraphStyle("t1", parent=st["title"], spaceAfter=4)}

    def say(notes, style, mark="", uz=True):
        for n in notes:
            story.append(Paragraph(mark + n["ru"], st[style]))
            if uz:
                story.append(Paragraph("<i>UZ:</i> " + n["uz"], st["small"]))

    story.append(Paragraph("Протокол ЭЭГ — NeuroLens", st["title"]))
    story.append(Paragraph("⚕ " + report.disclaimer_ru, st["small"]))
    p, c = signal.patient, signal.context
    # increment 238: the number is written by hand, the program never puts it into a file
    story += [Spacer(1, 6), Paragraph("Код или номер карты: " + "_" * 32, st["body"])]
    cells = [["Возраст", _fmt(p.age_years), "ПМВ (нед)", _fmt(p.postmenstrual_age_weeks), "Температура", _fmt(c.temperature_c)],
             ["Седация", ", ".join(c.sedatives) or "—", "ПЭП", ", ".join(c.antiseizure_meds) or "—", "Клин. вопрос", c.clinical_question or "—"]]
    cell = ParagraphStyle("cell", parent=st["body"], fontSize=7.5, leading=9.5)
    widths = [w * cm for w in (1.8, 4.1, 1.9, 4.1, 2.3, 3.5)]
    story += [Spacer(1, 4), _table([[Paragraph(escape(x), cell) for x in row] for row in cells], widths=widths), Spacer(1, 4),      # wrapped, never cut
              Paragraph("Жалоба / Shikoyat: " + (escape("; ".join(c.symptoms)) or "не указана / ko‘rsatilmagan"), st["body"]), Spacer(1, 6)]
    say(lead.get("first") or [], "crit", "‼ ")
    if report.critical_findings:
        story.append(Paragraph("Критические находки", st["h"]))
        say([f.text.model_dump() for f in report.critical_findings], "crit", "‼ ")
    notes = _state_lines(report, lead)
    if notes:
        story.append(Paragraph("Можно ли верить записи: требуется просмотр врача", st["h"]))
        say(notes, "crit", "⚠ ", uz=not uz_next)
        if uz_next:
            story.append(Paragraph("<i>UZ:</i> " + UZ_NEXT, st["small"]))
    if report.review_findings:
        story.append(Paragraph("Посмотреть (не критично)", st["h"]))
        say([f.text.model_dump() for f in report.review_findings], "review", "△ ")
        say(lead.get("review") or [], "review")
    if lead.get("calm"):
        story.append(Spacer(1, 6))
        say(lead["calm"], "body")
    verdict, basis = _verdict(report)
    story.append(Paragraph("Заключение", st["h"]))
    say(lead.get("half") or [], "crit")
    say([verdict], "body")
    if basis:
        ui = ui_texts()
        say([{g: ui[g]["basisshort"] for g in ("ru", "uz")}], "body")
    # under the conclusion of the program: who looked at the recording, not who agrees with it
    story += [Spacer(1, 16), Paragraph("Запись просмотрел врач: " + "_" * 30 + " &nbsp; Подпись: " + "_" * 14 + " &nbsp; Дата: " + "_" * 12, st["body"]),
              Paragraph("<i>UZ:</i> Yozuvni ko‘rgan shifokor, imzo, sana", st["small"])]
    return story


def _pages(story: list) -> int:
    from io import BytesIO

    doc = SimpleDocTemplate(BytesIO(), pagesize=A4, **_MARGINS)
    doc.build(story)
    return doc.page


def _uz_moves(report: LLMReport, signal: UnifiedSignal, lead: dict, st: dict) -> bool:
    """Whether the Uzbek of the warnings has to move to the next sheet for the first one to stay one page."""
    return _pages(first_sheet(report, signal, lead, st)) > 1


def first_sheet_pages(report: LLMReport, signal: UnifiedSignal, lead: dict | None = None) -> int:
    """How many pages the first sheet takes as it is printed; it must be one."""
    _register_fonts()
    st, lead = _styles(), lead or {}
    return _pages(first_sheet(report, signal, lead, st, _uz_moves(report, signal, lead, st)))


def build_pdf_report(
    report: LLMReport,
    detection: DetectionResult,
    signal: UnifiedSignal,
    montage_name: str,
    image_paths: Mapping[str, Path],
    out_path: str | Path,
    sleep: dict | None = None,
    lead: dict | None = None,
) -> Path:
    """``lead``: ``case_model.lead_notes``, the warnings of the case page (increment 236)."""
    lead = lead or {}
    _register_fonts()
    st = _styles()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, **_MARGINS)
    uz_next = _uz_moves(report, signal, lead, st)
    story = first_sheet(report, signal, lead, st, uz_next)
    story += [PageBreak(), Paragraph(DETAILS, st["title"]), Paragraph(
        f"Режим: {report.mode.value} &nbsp;&nbsp; Провайдер: {report.provider} &nbsp;&nbsp; "
        f"Монтаж: {montage_name} &nbsp;&nbsp; Референс: {signal.reference}", st["small"])]
    if uz_next:
        story.append(Paragraph("Ogohlantirishlar (UZ)", st["h"]))
        story += [Paragraph("⚠ " + n["uz"], st["body"]) for n in _state_lines(report, lead)]

    # protocol sections
    section_titles = {
        "background": "Фон", "epileptiform": "Эпилептиформные изменения",
        "ictal_acns": "Судороги / ACNS / ИИК", "causal": "Причинно-следственный анализ",
        "next_step": "Следующий шаг",
    }
    for key, title in section_titles.items():
        secs = [s for s in report.sections if s.key == key]
        if not secs:
            continue
        story.append(Paragraph(title, st["h"]))
        for s in secs:
            story.append(Paragraph(f"• {s.text.ru}", st["body"]))
            story.append(Paragraph(f"<i>UZ:</i> {s.text.uz}", st["small"]))
        story.append(Spacer(1, 4))

    # events table
    if detection.events:
        story.append(Paragraph("События", st["h"]))
        rows = [["Код", "Локализация", "Время, с", "Увер.", "ACNS"]]
        for e in detection.events[:24]:
            from ..layer6_interpret.deterministic_provider import side_words

            loc = side_words(e.localization.lateralization, list(e.localization.channels or []))[0]
            acns = ""
            if e.acns:
                bits = []
                if e.acns.frequency_hz is not None:
                    bits.append(f"{e.acns.frequency_hz}Гц")
                if e.acns.plus_features:
                    bits.append("".join(e.acns.plus_features))
                if e.acns.iic:
                    bits.append("ИИК")
                acns = " ".join(bits)
            rows.append([e.code, loc, f"{e.t_start:.0f}–{e.t_end:.0f}", f"{e.confidence:.2f}", acns])
        story.append(_table(rows, header=True))
        story.append(Spacer(1, 6))

    # sleep staging (hypnogram summary)
    if sleep:
        from .sleep_section import sleep_text

        s = sleep["summary"]
        pct = s["stage_percent_of_sleep"]
        eff = s.get("sleep_efficiency")
        story.append(Paragraph("Сон (автоматическое стадирование AASM)", st["h"]))
        story.append(_table([
            ["Время записи, мин", _fmt(s["time_in_bed_min"]), "Сон, мин", _fmt(s["total_sleep_min"])],
            ["Эффективность", "—" if eff is None else f"{100 * float(eff):.0f}%",
             "Латентность сна / REM, мин", f"{_fmt(s['sleep_latency_min'])} / {_fmt(s['rem_latency_min'])}"],
            ["N1 / N2 / N3 / REM, % сна", " / ".join(f"{float(pct.get(k, 0)):.0f}" for k in ("N1", "N2", "N3", "REM")),
             "Производные", sleep.get("derivations", "—")],
        ]))
        txt = sleep_text(sleep)
        story.append(Paragraph(txt.ru, st["small"]))
        story.append(Paragraph(f"<i>UZ:</i> {txt.uz}", st["small"]))
        img = _img(image_paths.get("hypnogram", "")) if image_paths.get("hypnogram") else None
        if img is not None:
            story.append(img)
        story.append(Spacer(1, 6))

    # how well such conclusions were checked; the conclusion itself is on the first sheet
    basis = _verdict(report)[1]
    conf = report.overall_confidence
    if basis or conf.value > 0:
        story.append(Paragraph("Насколько проверено заключение", st["h"]))
    if basis:
        story.append(Paragraph(basis["ru"] or "", st["body"]))
        story.append(Paragraph(f"<i>UZ:</i> {basis['uz'] or ''}", st["small"]))
    if conf.value > 0:
        story.append(Paragraph(f"Наибольшая оценка одной находки: {conf.value}. Это не вероятность того, что заключение верно.", st["small"]))

    # figures
    for name, cap in [("curves", "Размеченные кривые"), ("dsa_aeeg", "DSA + aEEG"),
                      ("topomap", "Топокарты"), ("regional_static", "Региональная карта коры (доли и полушария)"),
                      ("causal_graph", "Каузальный граф")]:
        img = _img(image_paths.get(name, "")) if image_paths.get(name) else None
        if img is not None:
            story.append(PageBreak())
            story.append(Paragraph(cap, st["h"]))
            if name == "regional_static":
                story.append(Paragraph("Скальповое картирование по 19 электродам 10-20: области и полушария, без локализации "
                                       "источников и без указания стороны очага. Коридор асимметрии — 2.5–97.5 процентили здоровых; "
                                       "выход за него не означает патологию.", st["small"]))
            story.append(img)

    # reasoning trace
    if report.reasoning_trace:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Цепочка рассуждений", st["h"]))
        for i, step in enumerate(report.reasoning_trace, 1):
            story.append(Paragraph(f"{i}. {step}", st["small"]))

    story.append(Spacer(1, 10))
    story.append(Paragraph("⚕ " + report.disclaimer_ru, st["small"]))
    story.append(Paragraph("⚕ " + report.disclaimer_uz, st["small"]))

    doc.build(story)
    return out_path


def _fmt(v) -> str:
    return "—" if v is None else str(v)


def _table(rows, header: bool = False, widths=None) -> Table:
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), _FONT),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#f4f4f4")]),
    ]
    if header:
        style += [("FONTNAME", (0, 0), (-1, 0), _FONT_B),
                  ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0e0e0"))]
    t.setStyle(TableStyle(style))
    return t
