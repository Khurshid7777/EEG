"""Shadow-pilot collector (docs/pilot_shadow_study_protocol.md): joins silent NeuroLens results with the final signed conclusions and computes the pre-defined endpoints.

    python scripts/pilot_collect.py RESULTS_DIR REFERENCE.csv OUT.md [--json OUT.json]

RESULTS_DIR: <id>/result.json or <id>.json (output of ``neurolens analyze --out``).  REFERENCE.csv columns:
    id, conclusion (normal|abnormal), age_years (optional), device (optional), epileptiform (0/1, doctor found discharges), seizure (0/1), processing_s (optional)
Only aggregate numbers and record ids are written (no names, no signal).  Not a clinical decision tool; thresholds of the success criteria are those of the protocol (to be approved by clinicians).
"""
import csv
import json
import sys
from pathlib import Path

from scipy.stats import beta

EPILEPTIFORM = {"spike", "sharp_wave", "spike_wave", "polyspike", "ied", "sharp"}
SEIZURE = {"ictal_ml", "seizure_candidate", "seizure"}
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
    codes = [e.get("code") for e in res.get("events", []) if not e.get("is_artifact_hypothesis")]
    rs = res.get("record_score")
    hours = (res.get("recording", {}).get("duration_s") or 0) / 3600
    cf = {c.get("code") for c in res.get("critical_findings", [])}
    return {"abnormal": None if (rs or {}).get("withheld") else (rs or {}).get("abnormal"),      # a withheld answer is no answer (increment 177)
            "has_epileptiform": any(c in EPILEPTIFORM for c in codes), "has_critical": bool(cf),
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
    out["review_lists"] = {
        "system_found_discharges_conclusion_normal": [r["id"] for r in rows if r["has_epileptiform"] and r["conclusion"] == "normal"],
        "doctor_found_discharges_system_normal": [r["id"] for r in rows if str(r.get("epileptiform")) == "1" and r["abnormal"] is False],
    }
    out["safety"] = {"critical_seizure_but_no_seizure_in_conclusion": [r["id"] for r in rows if r["critical_seizure"] and str(r.get("seizure")) == "0"],
                     "seizure_in_conclusion_no_critical_seizure": [r["id"] for r in rows if str(r.get("seizure")) == "1" and not r["critical_seizure"]],
                     "seizure_in_conclusion_only_yellow": [r["id"] for r in rows if str(r.get("seizure")) == "1" and not r["critical_seizure"] and r["yellow_seizure"]],
                     "seizure_in_conclusion_no_mark_at_all": [r["id"] for r in rows if str(r.get("seizure")) == "1" and not r["critical_seizure"] and not r["yellow_seizure"]]}
    return out


def render(o):
    ci = lambda x: f"{x[0]}–{x[1]}" if x else "—"  # noqa: E731
    p = o["overall"]
    L = ["# Отчёт теневого пилота (автоматически собран)", "", f"Записей в списке: {o['n_reference']}; обработано: {o['n_processed']}; не обработано/нет результата: {len(o['failed_or_missing'])}; система не оценила норма/отклонение: {len(o['not_assessed_by_system'])}.", "",
         "## Первичная точка", f"- Специфичность: {p['specificity']} (ДИ {ci(p['spec_ci'])}) на {p['n_normal']} нормальных; критерий {'выполнен' if o['primary_criterion']['specificity_met'] else 'не выполнен'}.",
         f"- Чувствительность: {p['sensitivity']} (ДИ {ci(p['sens_ci'])}) на {p['n_abnormal']} патологических; критерий {'выполнен' if o['primary_criterion']['sensitivity_met'] else 'не выполнен'}.", "", "## По группам", "| группа | норм. | спец. (ДИ) | патол. | чувств. (ДИ) |", "|---|---|---|---|---|"]
    for title, d in (("возраст", o["by_age_group"]), ("прибор", o["by_device"]), ("седативные", o["by_sedatives"])):
        for g, b in d.items():
            L.append(f"| {title}: {g} | {b['n_normal']} | {b['specificity']} ({ci(b['spec_ci'])}) | {b['n_abnormal']} | {b['sensitivity']} ({ci(b['sens_ci'])}) |")
    s = o["secondary"]
    L += ["", "## Вторичные", f"- Доля записей с критической пометкой: {s['share_with_critical']}, с жёлтой «посмотреть»: {s['share_with_yellow']}; кандидатов в события на час: {s['candidate_events_per_hour']}; медиана времени обработки, с: {s['processing_s_median']}.",
          "", "## К пересмотру (идентификаторы)", f"- Система нашла разряды, заключение «норма»: {o['review_lists']['system_found_discharges_conclusion_normal']}",
          f"- Врач нашёл разряды, система «норма»: {o['review_lists']['doctor_found_discharges_system_normal']}", "", "## Безопасность",
          f"- Критическая пометка приступа при заключении без приступов: {o['safety']['critical_seizure_but_no_seizure_in_conclusion']}",
          f"- Приступ в заключении без критической пометки: {o['safety']['seizure_in_conclusion_no_critical_seizure']}",
          f"  - из них с жёлтой пометкой «посмотреть»: {o['safety']['seizure_in_conclusion_only_yellow']}; без какой-либо пометки: {o['safety']['seizure_in_conclusion_no_mark_at_all']}",
          f"- Обработаны, но заключение врача не внесено ({len(o['results_without_reference'])}): {o['results_without_reference']}",
          f"- Заключение не выведено: {o['not_assessed_by_system']}", f"- Нет результата по записям: {o['failed_or_missing']}", f"- Врач не смог оценить (исключены из первичной точки): {o['unreadable_by_doctor']}", "", "Порог успеха и состав когорт — по протоколу, подлежат утверждению клиницистами; отчёт описательный, не клиническое решение."]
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
