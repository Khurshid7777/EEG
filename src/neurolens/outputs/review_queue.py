"""Review queue (increment 187, docs/increment187_report.md): the recordings of a day in the order they are offered to the doctor.

Only finished results are arranged, no detector or threshold of its own. Every recording stays in the list with the reason of its
place; what the program could not assess stands above what it found normal. An order of reading, not a triage of patients."""
from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping

from .case_dictionary import load_dictionary
from .case_model import build_case

GROUPS = ("Срочно: так отметили вы", "Есть красная отметка", "Программа не оценила: посмотрите сами", "Есть отклонения или сомнение", "Отклонений программа не нашла")
TAGS = ("", "красная отметка", "не оценена", "отклонения или сомнение", "")
# worst first; a code that is not here goes after them
RED = {"status_epilepticus_suspected": "возможен эпилептический статус", "status_criteria_by_candidates": "места, похожие на приступ, занимают столько времени, сколько при статусе",
       "ongoing_seizure": "похоже на приступ", "high_seizure_burden": "много приступов", "seizure_candidate": "вероятный приступ",
       "burst_suppression": "вспышка-подавление", "periodic_discharges": "похоже на периодические разряды", "iic_": "периодические разряды"}
_ORDER = list(RED)


def _red(code: str) -> str:
    return code if code in RED else "iic_" if code.startswith("iic_") else ""


def _severity(code: str) -> int:
    return _ORDER.index(_red(code)) if _red(code) else len(_ORDER)


def _probability(e: Mapping) -> float:
    return next((float(v["value"]) for v in e.get("evidence") or [] if v.get("feature") == "ml_probability"), float(e.get("confidence") or 0))


def _clock(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def _places(result: Mapping) -> str:
    best = sorted((e for e in result.get("events") or [] if e.get("group") == "ictal"), key=lambda e: (-_probability(e), e["t_start"]))[:3]
    return ", ".join(_clock(e["t_start"]) for e in best)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def place(result: Mapping | None, thresholds, problem: str | None = None, urgent: bool = False) -> dict:
    """{group, severity, margin, why}: the group (0 = first), the order inside it, and the reasons in words."""
    if result is None:
        return {"group": 0 if urgent else 2, "severity": 0, "margin": 0.0, "why": [f"{problem or 'не обработана'}; откройте запись сами"]}
    case, score = build_case(result, load_dictionary(), thresholds), result.get("record_score") or {}
    codes = sorted({c["code"] for c in case["critical"]}, key=_severity)
    margin = _logit(score["probability"]) - _logit(score["threshold"]) if score.get("probability") is not None and score.get("threshold") is not None else None
    why = [RED[_red(c)] if _red(c) else next(f["text"]["ru"] for f in case["critical"] if f["code"] == c)[:120] for c in codes]
    closed = case["unsupported_reason"] or case["blocked_reason"]
    if codes:
        group = 1
    elif closed or margin is None or not case["verdict"]:
        group = 2
    else:
        group = 3 if score.get("abnormal") or score.get("borderline") else 4
    if closed or group == 2:
        why.append(f"{((closed or {}).get('ru') or 'заключения нет').rstrip('. ')}. Посмотрите запись сами.")
    elif group == 3 or score.get("abnormal"):
        found = [f["title"]["ru"] for f in case["findings"][:2]]
        why.append(("картина отклонений" if score.get("abnormal") else "балл у самой границы") + (": " + "; ".join(found) if found else ""))
    if (spots := _places(result)) and (codes or any(f["code"] == "seizure_review" for f in case["review"])):
        why.append(f"места, похожие на приступ: {spots}")
    if any(f["code"] == "periodic_review" for f in case["review"]):
        why.append("слабая отметка: волны повторяются через равное время")
    if (c := case.get("change")) and (v := c["verdict"]) and v["before"] != v["now"]:                       # increment 196
        why.append("по сравнению с прошлой записью вывод сменился: было " + ("с отклонениями" if v["before"] == "abnormal" else "без отклонений"))
    if c and c["large"]:
        why.append("по сравнению с прошлой записью есть крупное изменение в числах")
    if result.get("loud_start"):
        why.append("громкое начало записи: программа могла пропустить приступ")
    return {"group": 0 if urgent else group, "severity": min(map(_severity, codes), default=len(_ORDER) + 1), "margin": margin or 0.0, "why": why or ["отклонений программа не нашла"]}


def sort_rows(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: (r["group"], r["severity"], -r["margin"], r["file"]))


STYLE = """body{font:16px/1.45 system-ui,sans-serif;margin:0 auto;padding:20px;max-width:900px;color:#1b2430;background:#fff}
h1{font-size:24px;margin:0 0 6px}h2{font-size:17px;margin:26px 0 6px}.n{color:#5b6675}.r{display:flex;gap:12px;padding:10px 0;border-top:1px solid #dde2e8}
.r b{overflow-wrap:anywhere}.r div{min-width:0;flex:1}.g0 h2,.g1 h2{color:#a3181f}.done{opacity:.45}.t{font-size:13px;border:1px solid;border-radius:9px;padding:0 8px;white-space:nowrap}.t1{color:#a3181f}a{color:#1f4e8c}input{width:20px;height:20px;margin-top:3px;flex:none}
@media(prefers-color-scheme:dark){body{background:#14181d;color:#e6eaef}.n{color:#a2adba}.r{border-color:#323a44}a{color:#8fbcf5}.g0 h2,.g1 h2,.t1{color:#ff9a9a}}"""


def render(rows: list[dict], key: str, ordered: bool = True) -> str:
    """One offline page. ``rows`` come sorted; ``ordered=False``: by file name, the page makes no claim about who goes first."""
    esc = html.escape

    def line(r):
        link = f' · <a href="{esc(r["href"])}">разбор записи</a>' if r.get("href") else ""
        age = f' <span class="n">возраст {esc(str(r["age"]))}</span>' if r.get("age") else ""
        tag = f' <span class="t t{r["group"]}">{TAGS[r["group"]]}</span>' if not ordered and TAGS[r["group"]] else ""
        return (f'<div class="r"><input type="checkbox" data-f="{esc(r["file"])}" aria-label="Просмотрена: {esc(r["file"])}"><div><b>{esc(r["file"])}</b>{tag}{age}{link}<br>'
                + "<br>".join(esc(w[:1].upper() + w[1:]) for w in r["why"]) + "</div></div>")
    order = ""
    if ordered:
        title = "Кого смотреть первым"
        body = "".join(f'<section class="g{g}"><h2>{GROUPS[g]}: {len(part)}</h2>' + "".join(map(line, part)) + "</section>"
                       for g in range(len(GROUPS)) if (part := [r for r in rows if r["group"] == g]))
    else:
        title = "Записи и отметки программы"
        first, rest = [r for r in rows if r["group"] == 0], sorted((r for r in rows if r["group"]), key=lambda r: r["file"])
        body = (f'<section class="g0"><h2>{GROUPS[0]}: {len(first)}</h2>' + "".join(map(line, first)) + "</section><h2>Остальные, по имени файла</h2>" if first else "") + "".join(map(line, rest))
        order = "Список идёт по имени файла, не по срочности: на проверке программа не смогла надёжно ставить записи с приступом выше. Смотрите пометки у каждой."
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{title}</title><style>{STYLE}</style></head><body>
<h1>{title}</h1><p>Записей: {len(rows)}. <span id="left"></span></p>
<p class="n">{order or "Это порядок чтения, а не диагноз и не оценка состояния человека."} Просмотреть нужно все записи: место внизу или отсутствие отметки не значит «здоров», приступ может оказаться и там.
Страница остаётся в клинике: в ней имена файлов.</p>{body}
<script>const K="neurolens-queue-"+{json.dumps(key)},all=[...document.querySelectorAll("input")];let s={{}};try{{s=JSON.parse(localStorage.getItem(K))||{{}}}}catch(e){{}}
const show=()=>{{all.forEach(i=>{{i.checked=!!s[i.dataset.f];i.closest(".r").classList.toggle("done",i.checked)}});document.getElementById("left").textContent="Осталось просмотреть: "+all.filter(i=>!i.checked).length}};
all.forEach(i=>i.onchange=()=>{{s[i.dataset.f]=i.checked;try{{localStorage.setItem(K,JSON.stringify(s))}}catch(e){{}}show()}});show()</script></body></html>"""
