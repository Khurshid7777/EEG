"""Increment 187: the order in which recordings of a day are offered to the doctor. Nothing is ever dropped from the list."""
import json
import sys
from pathlib import Path

import pytest

from neurolens.outputs.review_queue import place, render, sort_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def res(p=0.1, thr=0.2, crit=(), review=(), age=40, minutes=20, flags=(), events=(), borderline=False, **extra):
    text = {"ru": "текст", "uz": "t", "en": "t"}
    return {"recording": {"patient": {"age_years": age}, "context": {"recording_setting": "routine"}, "duration_s": minutes * 60, "quality": {"flags": list(flags)}},
            "critical_findings": [{"code": c, "text": text} for c in crit], "review_findings": [{"code": c, "text": text} for c in review],
            "record_score": {"probability": p, "threshold": thr, "abnormal": p >= thr, "borderline": borderline, "decides": True},
            "report": {"impression": {"ru": "Заключение", "uz": "x", "en": "x"}}, "events": list(events), **extra}


def row(name, result, configs, **kw):
    return {"file": name, **place(result, configs.thresholds, **kw)}


def test_the_order_of_the_groups(configs):
    rows = [row("norm", res(0.05), configs), row("abn", res(0.6), configs), row("failed", None, configs, problem="файл не читается"),
            row("red", res(0.05, crit=["seizure_candidate"]), configs), row("asked", res(0.01), configs, urgent=True), row("edge", res(0.19, borderline=True), configs)]
    assert [r["file"] for r in sort_rows(rows)] == ["asked", "red", "failed", "abn", "edge", "norm"]
    assert [r["group"] for r in sort_rows(rows)] == [0, 1, 2, 3, 3, 4]


def test_status_before_seizure_before_periodic(configs):
    rows = [row(c, res(crit=[c]), configs) for c in ("something_new", "periodic_discharges", "iic_lpds", "seizure_candidate", "status_epilepticus_suspected", "burst_suppression")]
    got = [r["file"] for r in sort_rows(rows)]
    assert got[:3] == ["status_epilepticus_suspected", "seizure_candidate", "burst_suppression"] and got[-1] == "something_new"


@pytest.mark.parametrize("kw", [dict(minutes=2), dict(age=None), dict(age=3), dict(flags=["insufficient_eeg_channels:5"]), dict(flags=["amplitude_implausible:x"])])
def test_what_the_program_could_not_assess_is_never_at_the_bottom(configs, kw):
    r = row("x", res(0.01, **kw), configs)
    assert r["group"] == 2 and ". Посмотрите запись сами." in r["why"][0] and ".." not in r["why"][0]


def test_a_red_mark_counts_even_when_there_is_no_conclusion(configs):
    assert row("child", res(age=3, crit=["seizure_candidate"]), configs)["group"] == 1


def test_no_score_at_all_is_not_a_normal_recording(configs):
    r = res()
    r["record_score"] = None
    assert row("x", r, configs)["group"] == 2


def test_the_reasons_name_places_to_look_at_and_a_loud_beginning(configs):
    ev = [{"code": "ictal_ml", "t_start": t, "t_end": t + 20, "group": "ictal", "confidence": 0.5, "metadata": {"review_candidate": "x"},
           "evidence": [{"feature": "ml_probability", "value": p}]} for t, p in ((65, 0.4), (312, 0.7))]
    why = " ".join(row("x", res(review=["seizure_review"], events=ev, loud_start=2.0), configs)["why"])
    assert "5:12, 1:05" in why and "начало" in why


def test_the_page_says_what_it_is_not_and_escapes_names(configs):
    rows = sort_rows([row("<b>Иванов</b>.edf", res(), configs), row("b.edf", res(crit=["seizure_candidate"]), configs)])
    html = render(rows, "k1", ordered=True)
    assert "<b>Иванов" not in html and "&lt;b&gt;Иванов" in html
    assert "не значит" in html and "просмотреть нужно все" in html.lower()
    assert "http://" not in html and "https://" not in html
    assert "первым" in render(rows, "k1", ordered=True) and "первым" not in render(rows, "k1", ordered=False)


def test_without_the_proof_the_list_goes_by_file_name_and_only_the_clinic_moves_a_record_up(configs):
    rows = [row("c.edf", res(crit=["seizure_candidate"]), configs), row("a.edf", res(), configs), row("b.edf", None, configs, problem="файл не читается"),
            row("z.edf", res(), configs, urgent=True)]
    page = render(sort_rows(rows), "k", ordered=False)
    assert page.index("<b>z.edf") < page.index("<b>a.edf") < page.index("<b>b.edf") < page.index("<b>c.edf")
    assert "не по срочности" in page and "красная отметка" in page and "не оценена" in page          # what each has is still seen at once
    assert "не по срочности" not in render(sort_rows(rows), "k", ordered=True)


def test_the_folder_run_keeps_every_file_and_does_not_analyse_twice(tmp_path, monkeypatch, configs):
    import review_queue as rq

    inp, work = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    for n in ("a.edf", "b.edf", "c.edf"):
        (inp / n).write_bytes(n.encode())
    (inp / "ages.csv").write_text("file;age_years;urgent\na.edf;40;\nb.edf;50;да\nc.edf;сорок;\nd.edf;30;да\n", encoding="utf-8")
    calls = []

    def fake(src, out, timeout, age=None, sedatives=None, setting=None):
        calls.append((src.name, age))
        if src.name == "c.edf":
            return "exit 1: broken"
        out.mkdir(parents=True)
        (out / "result.json").write_text(json.dumps(res(0.01)), encoding="utf-8")
    monkeypatch.setattr(rq, "analyze_one", fake)
    assert rq.run(inp, work) == 0
    page = (work / "queue.html").read_text(encoding="utf-8")
    assert max(page.index("<b>b.edf"), page.index("<b>d.edf")) < page.index("<b>a.edf") < page.index("<b>c.edf")          # b, d: urgent by the table; d: named in the table, no file
    assert ("c.edf", None) in calls
    n = len(calls)
    rq.run(inp, work)
    assert len(calls) == n + 1                                          # only the failed one is tried again


def test_it_refuses_the_folder_of_the_blind_study(tmp_path):
    import review_queue as rq

    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.edf").write_bytes(b"x")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "study_id.txt").write_text("1")
    with pytest.raises(SystemExit, match="проверк"):
        rq.run(tmp_path / "in", tmp_path / "work")
