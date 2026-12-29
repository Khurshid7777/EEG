"""Shadow-pilot runner: pseudonyms, resume, blinded form, report join (analysis itself is stubbed)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pilot_run as pr  # noqa: E402


def test_run_resume_form_and_report(tmp_path, monkeypatch):
    inp, work = tmp_path / "in", tmp_path / "work"
    (inp / "sub").mkdir(parents=True)
    for n in ("ivanov_1.edf", "sub/petrov.EDF", "notes.txt"):
        (inp / n).write_text("x")
    (inp / "ages.csv").write_text("file,age_years\nivanov_1.edf,34\n", encoding="utf-8")
    calls = []

    def stub(src, out, timeout, age=None):
        calls.append((src.name, age))
        if src.name == "petrov.EDF" and len(calls) == 2:
            return "exit 1: boom"
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps({"record_score": {"abnormal": False}, "events": [], "recording": {"duration_s": 1200}}))
        return None

    monkeypatch.setattr(pr, "analyze_one", stub)
    monkeypatch.setattr(pr, "file_problems", lambda path, age: [])
    monkeypatch.setattr(pr, "digest", lambda path: path.name)
    assert pr.run(inp, work, 10) == 0
    assert calls == [("ivanov_1.edf", "34"), ("petrov.EDF", None)]
    assert pr.run(inp, work, 10) == 0                       # only the failed record is repeated
    assert [c[0] for c in calls[2:]] == ["petrov.EDF"]
    (inp / "aaa.edf").write_text("x")                       # a new file does not renumber old ones
    pr.run(inp, work, 10)
    assert pr.load_map(work) == {"ivanov_1.edf": "P0001", "sub/petrov.EDF": "P0002", "aaa.edf": "P0003"}
    form = (work / "doctor_form.html").read_text(encoding="utf-8")
    assert "ivanov_1.edf" in form and "record_score" not in form and "/*DATA*/null" not in form
    ref = tmp_path / "c.csv"
    ref.write_text("\ufeffid,conclusion,age_years,device,epileptiform,seizure\nP0001,normal,34,A,0,0\n", encoding="utf-8")
    pr.report(work, ref)
    rep = (work / "report.md").read_text(encoding="utf-8")
    assert "ivanov" not in rep and "petrov" not in rep and "1 нормальных" in rep
    assert (work / "quality.html").exists()


def test_parallel_run_gives_the_same_books(tmp_path, monkeypatch):
    import threading
    import time

    inp = tmp_path / "in"
    inp.mkdir()
    for n in range(6):
        (inp / f"r{n}.edf").write_text("x")
    active, peak, lock = [0], [0], threading.Lock()

    def stub(src, out, timeout, age=None):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        if src.name == "r3.edf":
            return "exit 1: boom"
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text("{}")
        return None

    monkeypatch.setattr(pr, "analyze_one", stub)
    monkeypatch.setattr(pr, "file_problems", lambda path, age: [])
    monkeypatch.setattr(pr, "digest", lambda path: path.name)
    pr.run(inp, tmp_path / "a", 10)
    assert peak[0] == 1
    pr.run(inp, tmp_path / "b", 10, jobs=3)
    assert 1 < peak[0] <= 3
    books = [{p: (s["ok"], s["error"]) for p, s in json.loads((tmp_path / w / "status.json").read_text()).items()} for w in "ab"]
    assert books[0] == books[1] and len(books[0]) == 6 and books[0]["P0004"] == (False, "exit 1: boom")


def _edf(path, minutes=11, channels=19, flat=False, fs=200):
    import numpy as np
    import pyedflib

    from neurolens.layer1_ingest.file_check import STANDARD_1020

    names = STANDARD_1020[:channels]
    rng = np.random.default_rng(len(path.name))
    w = pyedflib.EdfWriter(str(path), len(names), file_type=pyedflib.FILETYPE_EDFPLUS)
    w.setSignalHeaders([{"label": f"EEG {n}-Ref", "dimension": "uV", "sample_frequency": fs, "physical_min": -500, "physical_max": 500,
                         "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""} for n in names])
    w.writeSamples([np.zeros(minutes * 60 * fs) if flat else rng.normal(0, 20, minutes * 60 * fs) for _ in names])
    w.close()


def test_every_bad_input_is_named_and_none_stops_the_run(tmp_path, monkeypatch):
    import shutil
    import time

    inp, work = tmp_path / "in", tmp_path / "work"
    inp.mkdir()
    _edf(inp / "good.edf")
    _edf(inp / "short.edf", minutes=5)
    _edf(inp / "eight.edf", channels=8)
    _edf(inp / "flat.edf", flat=True)
    _edf(inp / "z_age.edf")
    shutil.copy(inp / "good.edf", inp / "good_copy.edf")
    b = (inp / "good.edf").read_bytes()
    (inp / "cut.edf").write_bytes(b[: len(b) * 95 // 100])          # still longer than 10 minutes
    (inp / "garbage.edf").write_bytes(b"\xbb" * 5000)
    (inp / "empty.edf").write_bytes(b"")
    (inp / "ages.csv").write_text("file,age_years\ngood.edf,40\nz_age.edf,45 лет\nnobody.edf,50\n", encoding="utf-8")
    done = []

    def stub(src, out, timeout, age=None):
        done.append(src.name)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps({"record_score": {"abnormal": False}, "events": [], "recording": {"duration_s": 660}}))
        return None

    checking, check = [], pr.file_problems

    def alone(path, age):                       # pyedflib mixes the data of files read by several threads at once
        assert not checking
        checking.append(path)
        time.sleep(0.02)
        try:
            return check(path, age)
        finally:
            checking.pop()

    monkeypatch.setattr(pr, "file_problems", alone)
    monkeypatch.setattr(pr, "analyze_one", stub)
    assert pr.run(inp, work, 10, jobs=2) == 0
    assert done == ["good.edf"]
    ids, status = pr.load_map(work), json.loads((work / "status.json").read_text(encoding="utf-8"))
    why = {f: status[i]["error"] or "" for f, i in ids.items()}
    for f, word in {"short.edf": "10 минут", "eight.edf": "электрод", "flat.edf": "амплитуда", "z_age.edf": "не числом", "cut.edf": "обрезан",
                    "garbage.edf": "не читается", "empty.edf": "не читается"}.items():
        assert word in why[f], (f, why[f])
    assert ids["good.edf"] in why["good_copy.edf"]
    book = (work / "intake.csv").read_text(encoding="utf-8")
    assert "nobody.edf" in book and all(f in book for f in ids if f != "good.edf")
    form = (work / "doctor_form.html").read_text(encoding="utf-8")
    assert "good.edf" in form and "flat.edf" not in form
    ref = tmp_path / "c.csv"
    ref.write_text(f"id,conclusion,age_years,device,epileptiform,seizure\n{ids['good.edf']},normal,40,A,0,0\n", encoding="utf-8")
    pr.report(work, ref)
    rep = (work / "report.md").read_text(encoding="utf-8")
    assert "Исключены при приёме" in rep and ids["flat.edf"] in rep and ".edf" not in rep
    (inp / "ages.csv").write_text("file,age_years\ngood.edf,40\nz_age.edf,45\n", encoding="utf-8")   # the operator corrects the age
    pr.run(inp, work, 10)
    assert done == ["good.edf", "z_age.edf"] and "z_age.edf" in (work / "doctor_form.html").read_text(encoding="utf-8")


def test_a_table_saved_by_russian_excel_is_read(tmp_path):
    (tmp_path / "ages.csv").write_bytes("File;Age_years;Sedatives\r\nИванов 1.edf;45,5;диазепам, пропофол\r\nb.edf;60;нет\r\nc.edf;;да\r\n".encode("cp1251"))
    assert pr.load_ages(tmp_path) == {"Иванов 1.edf": "45.5", "b.edf": "60"}
    assert pr.load_sedatives(tmp_path) == {"Иванов 1.edf": ["диазепам", "пропофол"], "c.edf": ["препарат не назван"]}


def test_a_table_without_the_file_column_is_explained(tmp_path):
    import pytest

    (tmp_path / "ages.csv").write_text("имя,возраст\na.edf,40\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="нет колонки file"):
        pr.load_ages(tmp_path)


def test_conclusions_saved_again_by_excel_give_a_report(tmp_path):
    work = tmp_path / "w"
    for pid, abnormal, drugs in (("P0001", False, []), ("P0002", True, ["диазепам"])):
        (work / "results" / pid).mkdir(parents=True)
        (work / "results" / pid / "result.json").write_text(json.dumps(
            {"record_score": {"abnormal": abnormal}, "events": [], "recording": {"duration_s": 1200, "context": {"sedatives": drugs}}}), encoding="utf-8")
    (work / "status.json").write_text(json.dumps({p: {"ok": True, "seconds": 1.0} for p in ("P0001", "P0002")}))
    ref = tmp_path / "c.csv"
    ref.write_bytes("id;conclusion;age_years;device;epileptiform;seizure\r\nP0001;normal;40;Прибор;0;0\r\nP0002;normal;50;Прибор;0;0\r\n".encode("cp1251"))
    pr.report(work, ref)
    rep = (work / "report.md").read_text(encoding="utf-8")
    assert "2 нормальных" in rep and "| прибор: №1 | 2 |" in rep and "Прибор" not in rep
    assert "| седативные: да | 1 | 0.0" in rep and "| седативные: не указаны | 1 | 1.0" in rep


def test_real_run_with_a_russian_file_name(tmp_path):
    """No stub: the whole way a clinic goes, also run on Windows by CI."""
    import subprocess

    inp, work = tmp_path / "записи клиники", tmp_path / "работа"
    inp.mkdir()
    _edf(inp / "a.edf")
    (inp / "a.edf").rename(inp / "Иванов запись 1.edf")
    (inp / "ages.csv").write_bytes("file;age_years;sedatives\r\nИванов запись 1.edf;45;диазепам\r\n".encode("cp1251"))
    p = subprocess.run([sys.executable, str(Path(pr.__file__)), "run", str(inp), str(work)], capture_output=True)
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert json.loads((work / "status.json").read_text(encoding="utf-8"))["P0001"]["ok"], (work / "status.json").read_text(encoding="utf-8")
    res = json.loads((work / "results" / "P0001" / "result.json").read_text(encoding="utf-8"))
    assert res["recording"]["context"]["sedatives"] == ["диазепам"] and "Иванов" not in json.dumps(res, ensure_ascii=False)
    (tmp_path / "c.csv").write_text("id,conclusion,age_years,device,epileptiform,seizure\nP0001,normal,45,A,0,0\n", encoding="utf-8")
    p = subprocess.run([sys.executable, str(Path(pr.__file__)), "report", str(work), str(tmp_path / "c.csv")], capture_output=True)
    assert p.returncode == 0 and (work / "report.md").exists() and (work / "quality.html").exists(), p.stderr.decode("utf-8", "replace")
