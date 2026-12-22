import json

from neurolens.cli import main


def test_analyze_accepts_symptoms_and_handedness(demo_edf, tmp_path):
    assert main(["analyze", str(demo_edf), "--out", str(tmp_path), "--provider", "deterministic",
                 "--symptoms", "афазия; слабость в правой руке", "--handedness", "left"]) == 0
    c = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["clinico_eeg"]
    assert [r["symptom"] for r in c["rows"]] == ["афазия", "слабость в правой руке"]
    assert c["handedness_assumed"] == "left"
