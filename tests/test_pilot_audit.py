"""Increment 178: what the audit before the clinic check found."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pilot_run as pr  # noqa: E402


@pytest.fixture()
def clinic(tmp_path, monkeypatch):
    inp, work, calls = tmp_path / "in", tmp_path / "work", []
    inp.mkdir()

    def stub(src, out, timeout, age=None, sedatives=None):
        calls.append((src.name, age, sedatives))
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps({"record_score": {"abnormal": False}, "events": [], "recording": {"duration_s": 1200}}))
        return None

    monkeypatch.setattr(pr, "analyze_one", stub)
    monkeypatch.setattr(pr, "file_problems", lambda p, a: ["плохой файл"] if p.read_text() == "bad" else [])

    def go(table="", files=None, min_age=None):
        for n, t in (files or {}).items():
            (inp / n).write_text(t)
        (inp / "ages.csv").write_text("file,age_years,sedatives,repeat\n" + table, encoding="utf-8")
        calls.clear()
        pr.run(inp, work, 10, min_age=min_age)
        form = json.loads(re.search(r"const D=(\{.*?\}), KEY", (work / "doctor_form.html").read_text(encoding="utf-8"))[1])
        return list(calls), form

    go.inp, go.work = inp, work
    return go


def ref(clinic, rows):
    f = clinic.work.parent / "c.csv"
    f.write_text("id,conclusion,age_years,device,epileptiform,seizure\n" + rows, encoding="utf-8")
    pr.report(clinic.work, f)
    return (clinic.work / "report.md").read_text(encoding="utf-8")


def test_a_new_study_in_the_same_folder_gets_its_own_answers(clinic):
    import shutil

    one = clinic(files={"a.edf": "1"})[1]["study"]
    assert clinic()[1]["study"] == one
    shutil.rmtree(clinic.work)
    assert clinic()[1]["study"] != one
    page = (Path(pr.__file__).parent / "pilot_form.html").read_text(encoding="utf-8")
    assert "A[r.id].file!==r.file" in page


def test_a_corrected_age_or_file_is_analysed_again(clinic):
    assert clinic(files={"a.edf": "1"})[0] == [("a.edf", None, None)]
    assert clinic("a.edf,70,пропофол,\n")[0] == [("a.edf", "70", ["пропофол"])]
    assert clinic("a.edf,70,пропофол,\n")[0] == []
    assert len(clinic("a.edf,70,пропофол,\n", files={"a.edf": "2"})[0]) == 1
    clinic("a.edf,70,,\n", files={"a.edf": "bad"})
    assert not (clinic.work / "results" / "P0001").exists()


def test_no_typed_name_reaches_the_report(tmp_path, clinic):
    from importlib import reload

    clinic("a.edf,40,,\n", files={"a.edf": "1"})
    rep = ref(clinic, "P0001,normal,,Иванов И.И. 0123,0,0\n")
    assert "Иванов" not in rep and "прибор: №1" in rep and "возраст: 18-64" in rep
    assert "12.03.1985" not in " ".join(reload(pr).file_problems(Path("x.edf"), "Каримов 12.03.1985"))


def test_two_recordings_with_the_same_text_header_are_two_people(tmp_path):
    for d, data in (("p1", b"1"), ("p2", b"2")):
        (tmp_path / d).mkdir()
        (tmp_path / d / "eeg.vhdr").write_text("same")
        (tmp_path / d / "eeg.eeg").write_bytes(data)
    assert pr.digest(tmp_path / "p1/eeg.vhdr") != pr.digest(tmp_path / "p2/eeg.vhdr")


def test_records_without_the_doctors_answer_are_named(clinic):
    clinic(files={"a.edf": "1", "b.edf": "2"})
    assert "заключение врача не внесено (1): ['P0002']" in ref(clinic, "P0001,normal,40,,0,0\n")


def test_children_repeats_and_unknown_ages_are_not_accepted(clinic):
    calls, form = clinic("a.edf,40,,\nb.edf,7,,\nc.edf,50,,да\nd.edf,18,,нет\n", files={f"{n}.edf": n for n in "abcde"}, min_age=18)
    assert [c[0] for c in calls] == ["a.edf", "d.edf"] and [r["file"] for r in form["records"]] == ["a.edf", "d.edf"]
    rep = ref(clinic, "P0001,normal,40,,0,0\n")
    assert "меньше 18" in rep and "повторная" in rep and "возраст не указан" in rep


def test_the_same_number_twice_or_an_alien_one_stops_the_report(clinic):
    clinic(files={"a.edf": "1"})
    with pytest.raises(SystemExit, match="больше одного раза: P0001"):
        ref(clinic, "P0001,normal,,,0,0\nP0001,abnormal,,,0,0\n")
    with pytest.raises(SystemExit, match="нет в этой проверке"):
        ref(clinic, "P0009,normal,,,0,0\n")


def test_no_sedation_in_ordinary_words(tmp_path):
    said = ["не было", "не давали", "без седации", "нет данных", "нет", "диазепам", "да"]
    (tmp_path / "ages.csv").write_text("file,age_years,sedatives\n" + "".join(f"{i}.edf,40,{s}\n" for i, s in enumerate(said)), encoding="utf-8")
    assert pr.load_sedatives(tmp_path) == {"5.edf": ["диазепам"], "6.edf": ["препарат не назван"]}


def test_a_refused_file_that_was_taken_away_does_not_come_back(clinic):
    clinic(files={"a.edf": "1", "b.edf": "bad"})
    (clinic.inp / "b.edf").unlink()
    assert [r["file"] for r in clinic()[1]["records"]] == ["a.edf"]
    assert "Исключены" not in ref(clinic, "P0001,normal,,,0,0\n")


def test_texts_typed_into_the_recording_are_hidden():
    from neurolens.api.deid import deidentify_result

    out, _ = deidentify_result({"recording": {"markers": [{"text": "Patient Karimov 12.03.1985"}, {"text": "глаза закрыты Каримов"}, {"text": "boundary (recording paused 60 s)"}]},
                                "procedures": {"unrecognized_examples": ["Patient Karimov"]}})
    text = json.dumps(out, ensure_ascii=False)
    assert "Karimov" not in text and "Каримов" not in text and "1985" not in text and "paused 60 s" in text and "eyes_closed" in text
