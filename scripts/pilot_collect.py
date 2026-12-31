"""Shadow-pilot collector (docs/pilot_shadow_study_protocol.md): joins silent NeuroLens results with the final signed conclusions and computes the pre-defined endpoints.

    python scripts/pilot_collect.py RESULTS_DIR REFERENCE.csv OUT.md [--json OUT.json]

RESULTS_DIR: <id>/result.json or <id>.json (output of ``neurolens analyze --out``).  REFERENCE.csv columns:
    id, conclusion (normal|abnormal), age_years (optional), device (optional), epileptiform (0/1, doctor found discharges), seizure (0/1), processing_s (optional)
Only aggregate numbers and record ids are written (no names, no signal).  Not a clinical decision tool; thresholds of the success criteria are those of the protocol (to be approved by clinicians).
"""
import csv
import json
import re
import sys
from pathlib import Path

from scipy.stats import beta

EPILEPTIFORM = {"spike", "sharp_wave", "spike_wave", "polyspike", "ied", "sharp"}
SEIZURE = {"ictal_ml", "seizure_candidate", "seizure"}
CONFIDENT = 0.95            # the program's own threshold of a likely discharge (LEARNED_IED_PATHOLOGIC); without a score a mark counts
YELLOW = "seizure_review"   # not critical, shown to the doctor (D204)
CRIT_SPEC, CRIT_SPEC_LO, CRIT_SENS, CRIT_SENS_LO = 0.80, 0.75, 0.80, 0.70


def cp(k, n, a=0.05):
    """Clopper-Pearson two-sided interval."""
    if n == 0:
        return None
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return round(lo, 3), round(hi, 3)


def age_group(a):
    if a in (None, ""):
        return "unknown"
    a = float(a)
    return "<6" if a < 6 else "6-17" if a < 18 else "18-64" if a < 65 else "65+"


def load_results(d):
    out = {}
    for p in sorted(Path(d).iterdir()):
        f = p / "result.json" if p.is_dir() else p
        if f.suffix == ".json" and f.exists():
            try:
                out[p.stem if p.is_file() else p.name] = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                out[p.stem if p.is_file() else p.name] = None
    return out


def summarise(res):
    marks = [e for e in res.get("events", []) if e.get("code") in EPILEPTIFORM and not e.get("is_artifact_hypothesis")]
    score = lambda e: (e.get("metadata") or {}).get("ied_probability_learned")  # noqa: E731
    codes = [e.get("code") for e in res.get("events", []) if not e.get("is_artifact_hypothesis")]
    rs = res.get("record_score")
    hours = (res.get("recording", {}).get("duration_s") or 0) / 3600
    cf = {c.get("code") for c in res.get("critical_findings", [])}
    return {"abnormal": None if (rs or {}).get("withheld") else (rs or {}).get("abnormal"),      # a withheld answer is no answer (increment 177)
            "any_candidate": bool(marks), "has_epileptiform": any(score(e) is None or score(e) >= CONFIDENT for e in marks), "has_critical": bool(cf),
            "critical_seizure": bool(cf & SEIZURE), "yellow_seizure": any(c.get("code") == YELLOW for c in res.get("review_findings", [])),
            "sedatives": "да" if ((res.get("recording") or {}).get("context") or {}).get("sedatives") else "не указаны",
            "candidate_events": sum(c in SEIZURE or c in EPILEPTIFORM for c in codes), "hours": hours}


def collect(results, ref_rows):
    rows, failed, unmatched = [], [], []
    for r in ref_rows:
        res = results.get(r["id"])
        if res is None:
            failed.append(r["id"])
            continue
        s = summarise(res)
        rows.append({**r, **s})
    unmatched = sorted(set(results) - {r["id"] for r in ref_rows})
    ev = [r for r in rows if r["abnormal"] is not None]
    unassessed = [r["id"] for r in rows if r["abnormal"] is None]
    out = {"n_reference": len(ref_rows), "n_processed": len(rows), "failed_or_missing": failed, "results_without_reference": unmatched, "not_assessed_by_system": unassessed,
           "unreadable_by_doctor": [r["id"] for r in rows if r["conclusion"] not in ("normal", "abnormal")]}

    def block(sub):
        n_norm = [r for r in sub if r["conclusion"] == "normal"]
        n_abn = [r for r in sub if r["conclusion"] == "abnormal"]
        tn = sum(1 for r in n_norm if not r["abnormal"])
        tp = sum(1 for r in n_abn if r["abnormal"])
        return {"n_normal": len(n_norm), "tn": tn, "specificity": round(tn / len(n_norm), 3) if n_norm else None, "spec_ci": cp(tn, len(n_norm)),
                "n_abnormal": len(n_abn), "tp": tp, "sensitivity": round(tp / len(n_abn), 3) if n_abn else None, "sens_ci": cp(tp, len(n_abn))}

    out["overall"] = block(ev)
    out["by_age_group"] = {g: block([r for r in ev if age_group(r.get("age_years")) == g]) for g in sorted({age_group(r.get("age_years")) for r in ev})}
    # the field is free text and the report leaves the clinic: the devices are numbered, not named
    names = sorted({r["device"] for r in ev if r.get("device")})
    number = lambda r: f"№{names.index(r['device']) + 1}" if r.get("device") else "не указан"  # noqa: E731
    out["by_device"] = {g: block([r for r in ev if number(r) == g]) for g in sorted({number(r) for r in ev})}
    out["by_sedatives"] = {g: block([r for r in ev if r["sedatives"] == g]) for g in sorted({r["sedatives"] for r in ev})}
    o = out["overall"]
    out["primary_criterion"] = {"specificity_met": bool(o["spec_ci"] and o["specificity"] >= CRIT_SPEC and o["spec_ci"][0] >= CRIT_SPEC_LO),
                                "sensitivity_met": bool(o["sens_ci"] and o["sensitivity"] >= CRIT_SENS and o["sens_ci"][0] >= CRIT_SENS_LO),
                                "note": "criteria per protocol section 3 (subject to clinical approval); not met if too few records"}
    hrs = sum(r["hours"] for r in rows)
    out["secondary"] = {"share_with_critical": round(sum(r["has_critical"] for r in rows) / len(rows), 3) if rows else None,
                        "share_with_yellow": round(sum(r["yellow_seizure"] for r in rows) / len(rows), 3) if rows else None,
                        "candidate_events_per_hour": round(sum(r["candidate_events"] for r in rows) / hrs, 2) if hrs else None,
                        "processing_s_median": sorted([float(r["processing_s"]) for r in rows if r.get("processing_s")])[len([1 for r in rows if r.get("processing_s")]) // 2] if any(r.get("processing_s") for r in rows) else None}
    out["secondary"]["normal_with_any_candidate"] = sum(r["any_candidate"] for r in rows if r["conclusion"] == "normal")
    out["secondary"]["n_normal"] = sum(r["conclusion"] == "normal" for r in rows)
    out["secondary"]["n"] = len(rows)
    out["secondary"]["with_critical"], out["secondary"]["with_yellow"] = sum(r["has_critical"] for r in rows), sum(r["yellow_seizure"] for r in rows)
    out["review_lists"] = {
        "system_abnormal_conclusion_normal": [r["id"] for r in ev if r["abnormal"] and r["conclusion"] == "normal"],
        "system_normal_conclusion_abnormal": [r["id"] for r in ev if not r["abnormal"] and r["conclusion"] == "abnormal"],
        "doctor_found_discharges_system_not_confident": [r["id"] for r in rows if str(r.get("epileptiform")) == "1" and not r["has_epileptiform"]],
        "system_found_discharges_conclusion_normal": [r["id"] for r in rows if r["has_epileptiform"] and r["conclusion"] == "normal"],
        "doctor_found_discharges_system_normal": [r["id"] for r in rows if str(r.get("epileptiform")) == "1" and r["abnormal"] is False],
    }
    out["blank"] = {k: [r["id"] for r in rows if str(r.get(k) or "").strip() not in ("0", "1")] for k in ("seizure", "epileptiform")}
    at = re.compile(r"мин:с: ([\d:, ]+)\)")
    out["red_at"] = {i: m.group(1) for i, res in results.items() if res for c in res.get("critical_findings", []) if c.get("code") in SEIZURE and (m := at.search((c.get("text") or {}).get("ru", "")))}
    out["safety"] = {"critical_seizure_but_no_seizure_in_conclusion": [r["id"] for r in rows if r["critical_seizure"] and str(r.get("seizure")) == "0"],
                     "seizure_in_conclusion_no_critical_seizure": [r["id"] for r in rows if str(r.get("seizure")) == "1" and not r["critical_seizure"]],
                     "seizure_in_conclusion_only_yellow": [r["id"] for r in rows if str(r.get("seizure")) == "1" and not r["critical_seizure"] and r["yellow_seizure"]],
                     "seizure_in_conclusion_no_mark_at_all": [r["id"] for r in rows if str(r.get("seizure")) == "1" and not r["critical_seizure"] and not r["yellow_seizure"]]}
    return out


def render(o):
    """For a person: what came out, what to look at, then the details."""
    pct = lambda x: "—" if x is None else f"{100 * x:.0f}%"  # noqa: E731
    span = lambda c: f"от {pct(c[0])} до {pct(c[1])}" if c else "—"  # noqa: E731
    ids = lambda name, l: f"- {name} ({len(l)}): {', '.join(l) if l else 'нет'}"  # noqa: E731
    p, s, r, safe = o["overall"], o["secondary"], o["review_lists"], o["safety"]

    def verdict(share, ci, need, need_lo):
        if share is None:
            return ""
        if share >= need and ci[0] >= need_lo:
            return "условие протокола выполнено"
        return "мало записей, чтобы подтвердить" if share >= need else "условие протокола не выполнено"

    norm = f"- Из {p['n_normal']} нормальных записей программа назвала нормой {p['tn']} ({pct(p['specificity'])}, вероятно {span(p['spec_ci'])}): {verdict(p['specificity'], p['spec_ci'], CRIT_SPEC, CRIT_SPEC_LO)}." if p["n_normal"] else "- Нормальных записей нет, судить нельзя."
    abn = f"- Из {p['n_abnormal']} записей с отклонением программа отметила {p['tp']} ({pct(p['sensitivity'])}, вероятно {span(p['sens_ci'])}): {verdict(p['sensitivity'], p['sens_ci'], CRIT_SENS, CRIT_SENS_LO)}." if p["n_abnormal"] else "- Записей с отклонением нет, судить нельзя."
    L = ["# Отчёт тихого режима: программа и заключения врачей", "", "## Главное",
         f"- Записей в списке: {o['n_reference']}, посчитано: {o['n_processed']}.", norm, abn,
         f"- Красная пометка стоит у {s['with_critical']} из {s['n']}, жёлтая «посмотреть» у {s['with_yellow']} из {s['n']}." + (" Жёлтая стоит почти у всех, поэтому сама по себе ничего не значит." if s["n"] and s["with_yellow"] > .8 * s["n"] else ""),
         "", "## Что пересмотреть", "Врач смотрит эти записи заново и пишет причину: вариант нормы, дремота, помеха, пропуск врача или ошибка программы. В скобках минута и секунда, где смотреть.", "", "**Приступы, смотреть первыми**",
         ids("в заключении приступ, программа не отметила совсем", safe["seizure_in_conclusion_no_mark_at_all"]), ids("в заключении приступ, у программы только жёлтая пометка", safe["seizure_in_conclusion_only_yellow"]),
         ids("красная пометка приступа, в заключении приступов нет", [i + (f" ({o['red_at'][i]})" if i in o["red_at"] else "") for i in safe["critical_seizure_but_no_seizure_in_conclusion"]]), "", "**Норма или отклонение**",
         ids("врач «отклонение», программа «норма»", r["system_normal_conclusion_abnormal"]), ids("врач «норма», программа «отклонение»", r["system_abnormal_conclusion_normal"]), "", "**Разряды**",
         ids("программа уверена в разряде, врач «норма»", r["system_found_discharges_conclusion_normal"]), ids("врач нашёл разряды, программа в них не уверена", r["doctor_found_discharges_system_not_confident"]),
         ids("врач нашёл разряды, программа «норма»", r["doctor_found_discharges_system_normal"]),
         f"- Программа в каждой записи выбирает несколько самых острых волн, даже у здоровых (здесь у {s['normal_with_any_candidate']} из {s['n_normal']} нормальных). В список попадают только волны с оценкой не ниже {str(CONFIDENT).replace('.', ',')}. Но низкая оценка разряд не исключает.",
         "", "**Не вошло в подсчёт**", ids("нет результата", o["failed_or_missing"]), ids("программа не дала заключения", o["not_assessed_by_system"]), ids("врач не смог оценить", o["unreadable_by_doctor"]), ids("посчитано, но заключение врача не внесено", o["results_without_reference"]),
         *([ids("не заполнено, были ли приступы", o["blank"]["seizure"])] if o["blank"]["seizure"] else []), *([ids("не заполнено, были ли разряды", o["blank"]["epileptiform"])] if o["blank"]["epileptiform"] else []),
         "", "## Подробно", "| группа | нормальных | названы нормой | с отклонением | отмечены |", "|---|---|---|---|---|"]
    cell = lambda share, c: f"{pct(share)} ({span(c)})" if share is not None else "—"  # noqa: E731
    for title, d in (("возраст", o["by_age_group"]), ("прибор", o["by_device"]), ("успокоительные", o["by_sedatives"])):
        for g, b in d.items():
            g = "не указан" if g == "unknown" else g
            L.append(f"| {title}: {g} | {b['n_normal']} | {cell(b['specificity'], b['spec_ci'])} | {b['n_abnormal']} | {cell(b['sensitivity'], b['sens_ci'])} |")
    time = f" Время на запись: обычно {s['processing_s_median']:.0f} с." if s["processing_s_median"] is not None else ""
    L += ["", f"Кандидатов в события на час записи: {'—' if s['candidate_events_per_hour'] is None else str(s['candidate_events_per_hour']).replace('.', ',')} (вместе с неуверенными).{time}",
          "", f"Условия протокола: нормальных узнано не меньше {pct(CRIT_SPEC)} и вероятно не ниже {pct(CRIT_SPEC_LO)}; отклонений отмечено не меньше {pct(CRIT_SENS)} и вероятно не ниже {pct(CRIT_SENS_LO)}. Их должны утвердить врачи. «Вероятно» означает 95-процентный доверительный интервал. Заключение врача принято за верное, хотя врачи тоже расходятся. Отчёт ничего не решает о лечении."]
    return "\n".join(L) + "\n"


def main(argv):
    results = load_results(argv[1])
    with open(argv[2], newline="", encoding="utf-8") as f:
        ref = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    out = collect(results, ref)
    Path(argv[3]).write_text(render(out), encoding="utf-8")
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(render(out))


if __name__ == "__main__":
    main(sys.argv)
