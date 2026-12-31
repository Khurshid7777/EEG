"""Synthetic tests of the shadow-pilot collector."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pilot_collect as pc  # noqa: E402


def result(abnormal, events=(), crit=(), hours=0.5):
    return {"record_score": None if abnormal is None else {"abnormal": abnormal}, "events": [{"code": c} for c in events],
            "critical_findings": [{"code": c} for c in crit], "recording": {"duration_s": hours * 3600}}


def test_cp_and_age():
    assert pc.cp(0, 10)[0] == 0.0 and pc.cp(10, 10)[1] == 1.0 and pc.cp(5, 0) is None
    lo, hi = pc.cp(80, 100)
    assert 0.70 < lo < 0.72 and 0.87 < hi < 0.89
    assert [pc.age_group(x) for x in (None, 3, 10, 40, 80)] == ["unknown", "<6", "6-17", "18-64", "65+"]


def test_collect_end_to_end(tmp_path):
    res, ref = tmp_path / "res", []
    res.mkdir()
    for i in range(40):   # 40 normal: 36 judged normal by the system
        (res / f"n{i}.json").write_text(json.dumps(result(i >= 36, events=["spike"] if i == 0 else [])))
        ref.append({"id": f"n{i}", "conclusion": "normal", "age_years": "30", "device": "A", "epileptiform": "0", "seizure": "0"})
    for i in range(30):   # 30 abnormal: 27 detected; one critical seizure without seizure in conclusion
        (res / f"a{i}.json").write_text(json.dumps(result(i < 27, crit=["seizure_candidate"] if i == 0 else [])))
        ref.append({"id": f"a{i}", "conclusion": "abnormal", "age_years": "5", "device": "B", "epileptiform": "1" if i >= 27 else "0", "seizure": "0"})
    ref.append({"id": "missing", "conclusion": "normal"})
    (res / "extra.json").write_text(json.dumps(result(True)))
    (res / "n_unassessed.json").write_text(json.dumps(result(None)))
    ref.append({"id": "n_unassessed", "conclusion": "normal"})
    o = pc.collect(pc.load_results(res), ref)
    assert o["overall"]["tn"] == 36 and o["overall"]["tp"] == 27 and o["overall"]["specificity"] == 0.9
    assert o["failed_or_missing"] == ["missing"] and o["results_without_reference"] == ["extra"] and o["not_assessed_by_system"] == ["n_unassessed"]
    assert o["by_age_group"]["<6"]["tp"] == 27 and o["by_device"]["№1"]["tn"] == 36
    assert o["review_lists"]["system_found_discharges_conclusion_normal"] == ["n0"]
    assert o["review_lists"]["doctor_found_discharges_system_normal"] == ["a27", "a28", "a29"]
    assert o["safety"]["critical_seizure_but_no_seizure_in_conclusion"] == ["a0"]
    assert o["primary_criterion"]["specificity_met"] is True      # 0.90, lower bound ~0.76
    assert o["primary_criterion"]["sensitivity_met"] is True      # 0.90, lower bound ~0.74
    assert "Отчёт тихого режима" in pc.render(o)
    csvp = tmp_path / "ref.csv"
    with open(csvp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "conclusion", "age_years", "device", "epileptiform", "seizure"])
        w.writeheader()
        for r in ref[:3]:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    pc.main(["x", str(res), str(csvp), str(tmp_path / "o.md"), "--json", str(tmp_path / "o.json")])
    assert (tmp_path / "o.md").exists() and json.loads((tmp_path / "o.json").read_text())["n_reference"] == 3


def test_an_answer_the_program_withheld_is_not_counted_as_its_answer():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from pilot_collect import collect, render

    res = lambda **score: {"record_score": {"abnormal": True, **score}, "events": [], "recording": {"duration_s": 1200}}  # noqa: E731
    out = collect({"P1": res(), "P2": res(withheld="band_cut")}, [{"id": "P1", "conclusion": "abnormal"}, {"id": "P2", "conclusion": "abnormal"}])
    assert out["overall"]["n_abnormal"] == 1 and out["not_assessed_by_system"] == ["P2"]
    assert "программа не дала заключения (1): P2" in render(out)


# ---- increment 203: the report a person can act on
def spike(p):
    return {"code": "spike", "metadata": {} if p is None else {"ied_probability_learned": p}}


def res(abnormal=False, events=(), crit=(), yellow=False):
    return {"record_score": {"abnormal": abnormal}, "events": list(events), "critical_findings": [{"code": c} for c in crit], "review_findings": [{"code": "seizure_review"}] if yellow else [], "recording": {"duration_s": 1200}}


def ref(i, conclusion="normal", **k):
    return {"id": i, "conclusion": conclusion, "epileptiform": "0", "seizure": "0", **k}


def test_only_confident_discharges_go_to_the_review_list():
    """Every recording gets up to eight sharpest waves; that alone is not a finding."""
    r = {"P1": res(events=[spike(.01)] * 8), "P2": res(events=[spike(.02), spike(.97)]), "P3": res(events=[spike(None)]), "P4": res(events=[spike(.96)]), "P5": res(events=[spike(.3)])}
    o = pc.collect(r, [ref("P1"), ref("P2"), ref("P3"), ref("P4", "abnormal", epileptiform="1"), ref("P5", "abnormal", epileptiform="1")])
    assert o["review_lists"]["system_found_discharges_conclusion_normal"] == ["P2", "P3"]
    assert o["review_lists"]["doctor_found_discharges_system_not_confident"] == ["P5"]
    assert o["secondary"]["normal_with_any_candidate"] == 3
    text = pc.render(o)
    assert "P2, P3" in text and "низкая оценка разряд не исключает" in text and "[" not in text


def test_every_disagreement_is_listed():
    r = {"P1": res(True), "P2": res(False), "P3": res(False), "P4": res(True)}
    o = pc.collect(r, [ref("P1"), ref("P2"), ref("P3", "abnormal"), ref("P4", "abnormal")])
    assert o["review_lists"]["system_abnormal_conclusion_normal"] == ["P1"] and o["review_lists"]["system_normal_conclusion_abnormal"] == ["P3"]
    text = pc.render(o)
    assert "врач «норма», программа «отклонение» (1): P1" in text and "врач «отклонение», программа «норма» (1): P3" in text


def test_the_report_is_written_for_a_person():
    r = {f"P{i}": res(i % 5 == 0, yellow=True) for i in range(1, 21)}
    text = pc.render(pc.collect(r, [ref(f"P{i}", age_years="40") for i in range(1, 21)]))
    assert "None" not in text and "True" not in text and "80%" in text and "20 нормальных" in text and "нормой 16 (80%" in text
    assert "Записей с отклонением нет, судить нельзя" in text
    assert "мало записей" in text                                             # 80% on twenty is not a passed criterion
    assert text.index("## Главное") < text.index("## Что пересмотреть") < text.index("## Подробно")


def test_the_threshold_is_the_one_the_program_uses():
    from neurolens.layer5_reasoning.physiology import LEARNED_IED_PATHOLOGIC

    assert pc.CONFIDENT == LEARNED_IED_PATHOLOGIC


def test_nothing_personal_or_free_text_gets_in():
    o = pc.collect({"P1": res()}, [ref("P1", device="Иванов кабинет 3", age_years="40")])
    assert "Иванов" not in pc.render(o)


def test_a_field_the_doctor_left_empty_is_not_a_no():
    o = pc.collect({"P1": res(crit=["seizure_candidate"]), "P2": res()}, [{"id": "P1", "conclusion": "normal", "seizure": "", "epileptiform": ""}, ref("P2")])
    assert "не заполнено, были ли приступы (1): P1" in pc.render(o) and "не заполнено, были ли разряды (1): P1" in pc.render(o)


def test_refused_recordings_are_grouped_by_the_reason():
    import pilot_run

    text = pilot_run.refused_text({"P1": "запись 9.88 мин: короче 10 минут, по протоколу не включается", "P2": "запись 6.1 мин: короче 10 минут, по протоколу не включается", "P3": "возраст меньше 18 лет: по условиям не включается"})
    assert "короче 10 минут, по протоколу не включается (2): P1, P2" in text and "возраст меньше 18 лет: по условиям не включается (1): P3" in text and "Не приняты: 3" in text


def test_the_red_list_gives_the_minute_to_open():
    r = {"P1": res(), "P2": res(crit=["seizure_candidate"])}
    r["P1"]["critical_findings"] = [{"code": "seizure_candidate", "text": {"ru": "Кандидаты (2, самый длинный ~98 с; начало, мин:с: 6:52, 11:05): модель. Место 6:52 приходится на пробу 9:59."}}]
    assert "красная пометка приступа, в заключении приступов нет (2): P1 (6:52, 11:05), P2" in pc.render(pc.collect(r, [ref("P1"), ref("P2")]))
