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
