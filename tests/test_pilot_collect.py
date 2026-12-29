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
    assert "Отчёт теневого пилота" in pc.render(o)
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
    assert "Заключение не выведено: ['P2']" in render(out)
