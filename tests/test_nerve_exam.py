"""Increment 180: the examination points to the structure a textbook names; dangerous signs come first."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_atlas as atlas  # noqa: E402
import nerve_exam as exam  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")


def ask(tmp_path, *cases):
    def marks(text):
        return {k if "|" in k else k + "|L": v for k, v in (w.split("=") for w in text.split())}

    (tmp_path / "e.json").write_text(json.dumps(exam_data()), encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps([marks(c) for c in cases]), encoding="utf-8")
    p = subprocess.run(["node", str(ROOT / "scripts/nerve_exam_check.js"), str(tmp_path / "e.json"), str(tmp_path / "c.json")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


CASES = {      # marks on the left unless said otherwise -> the only best explanation
    "wrist_ext=bad fing_ext=bad s_web=bad elb_ext=ok fing_abd=ok": "radial|L",
    "fing_ext=bad wrist_ext=ok s_web=ok elb_ext=ok s_middle=ok": "deep_radial|L",
    "wrist_ext=bad fing_ext=bad fing_abd=bad fist=bad s_web=ok": "brain_hand|R",
    "s_index=bad s_middle=bad thumb_abd=bad tinel_wrist=bad s_web=ok s_little=ok": "median|L",
    "s_little=bad fing_abd=bad s_inner_arm=ok thumb_abd=ok": "ulnar|L",
    "s_little=bad s_inner_arm=bad fing_abd=bad thumb_abd=bad ring=bad spurling=bad": "C8|L",
    "elb_ext=bad fing_ext=bad s_middle=bad r_triceps=low spurling=bad": "C7|L",
    "sh_abd=bad s_shoulder=bad elb_flex=ok sh_ext=ok": "axillary|L",
    "sh_abd=bad elb_flex=bad sh_ext=bad r_biceps=low s_shoulder=bad s_outer_arm=ok": "C5|L",
    "foot_up=bad toe_up=bad foot_out=bad s_foot_top=bad foot_in=ok hip_abd=ok": "fibular|L",
    "foot_up=bad toe_up=bad foot_in=bad hip_abd=bad s_foot_top=bad slr=bad": "L5|L",
    "foot_up=bad foot_down=bad foot_in=bad knee_flex=bad r_ankle=low s_sole=bad s_foot_top=bad": "sciatic|L",
    "foot_up=bad toe_up=bad babinski=bad r_ankle=high": "brain_leg|R",
    "foot_down=bad r_ankle=low s_foot_edge=bad slr=bad": "S1|L",
    "knee_ext=bad r_knee=low s_inner_shin=bad s_thigh=bad hip_add=ok": "femoral|L",
    "s_outer_thigh=bad knee_ext=ok r_knee=ok hip_flex=ok": "lateral_cutaneous|L",
    "brow=bad eye=bad smile=bad": "facial|L",
    "smile=bad brow=ok eye=ok fing_abd=bad": "brain_face|R",
    "s_sole=bad s_sole|R=bad r_ankle=low r_ankle|R=low vibration=bad vibration|R=bad": "poly",
    "foot_up=bad foot_up|R=bad babinski=bad babinski|R=bad r_knee=high r_knee|R=high": "cord",
    "saddle|M=bad r_ankle=low r_ankle|R=low foot_down=bad": "cauda",
}


def test_textbook_cases_are_recognised(tmp_path):
    got = ask(tmp_path, *CASES)
    wrong = [(c, want, g["top"], g["tie"], g["left"]) for (c, want), g in zip(CASES.items(), got) if not g["top"] or g["top"][0] != want or g["left"]]
    assert not wrong, "\n".join(map(str, wrong))


def test_mirrored_marks_give_the_mirrored_answer(tmp_path):
    flip = lambda c: " ".join(w if "|M" in w else w.replace("|R", "|L") if "|R" in w else w.replace("=", "|R=") for w in c.split())  # noqa: E731
    got = ask(tmp_path, *map(flip, CASES))
    turn = {"L": "R", "R": "L"}
    for (c, want), g in zip(CASES.items(), got):
        assert g["top"][0] == (want[:-1] + turn[want[-1]] if "|" in want else want), c


def test_the_next_test_divides_the_likely_causes(tmp_path):
    a, b, c = ask(tmp_path, "foot_up=bad toe_up=bad sudden|M=ok", "s_little=bad sudden|M=ok", "wrist_ext=bad fing_ext=bad sudden|M=ok")
    assert {"fibular|L", "L5|L"} <= set(a["tie"]) and a["next"].split("|")[0] in ("hip_abd", "foot_in", "babinski", "foot_out", "foot_down", "r_ankle", "s_foot_top")
    assert b["next"] and c["next"] and all(x["next"].endswith("|L") for x in (a, b, c))


def test_while_the_brain_is_possible_the_onset_is_asked_first(tmp_path):
    hand, forehead = ask(tmp_path, "wrist_ext=bad", "brow=bad eye=bad smile=bad")
    assert hand["next"] == "sudden|M" and forehead["next"] != "sudden|M"


def test_dangerous_signs_are_said_whatever_the_cause(tmp_path):
    got = ask(tmp_path, "speech|M=bad", "sudden|M=bad fing_ext=bad", "smile=bad fing_abd=bad", "saddle|M=bad", "breath|M=bad", "babinski=bad babinski|R=bad",
              "rising|M=bad foot_up=bad foot_up|R=bad", "s_index=bad", "brow=bad smile=bad eye=bad")
    assert [bool(g["urgent"]) for g in got] == [True] * 7 + [False] * 2 and "инсульт" in got[1]["urgent"][0]


def test_nothing_is_said_without_a_finding_and_two_causes_are_not_forced_into_one(tmp_path):
    none, two = ask(tmp_path, "foot_up=ok s_index=ok", "s_index=bad tinel_wrist=bad s_outer_thigh|R=bad")
    assert none["top"] == [] and two["left"]


def test_every_test_points_to_known_things():
    for k, (kind, part, name, how, nerves, roots, spot) in exam.TESTS.items():
        assert set(nerves) <= set(atlas.COURSE) and set(roots) <= set(exam.ROOT_NAMES), k
        assert spot is None or spot in (exam.MUSCLES if kind in ("power", "reflex") else atlas.COURSE), k
        assert name and how and part in ("hand", "leg", "face", "sign") and kind in ("power", "sense", "reflex", "sign")
    for c, tests in exam.COMPLAINTS.items():
        assert set(tests) <= set(exam.TESTS), c
    for k, tests in exam.CORE.items():
        for t in tests:
            assert k in exam.TESTS[t][4] + exam.TESTS[t][5], (k, t)


def test_the_answers_of_a_physician_come_into_the_page(tmp_path, monkeypatch):
    import apply_nerve_review as ar
    import build_nerve_page as page

    monkeypatch.setattr(page, "REVIEW", tmp_path / "r.json")
    monkeypatch.setattr(ar, "QUESTIONS", tmp_path / "q.md")
    h = {k: v["h"] for k, v in page.review_items().items()}
    got = ar.merge({"kind": "nerve_review", "items": {
        "card:median": {"h": h["card:median"], "state": "ok"}, "card:ulnar": {"h": h["card:ulnar"], "state": "fix", "text": "Как надо <b>x</b>"},
        "test:r_knee": {"h": h["test:r_knee"], "state": "ask", "text": "А если лежит?"}, "card:radial": {"h": "old", "state": "ok"}, "card:tibial": {"h": h["card:tibial"], "state": "fix", "text": " "}}}, "2026-12-30")
    assert (got["ok"], got["fix"], got["ask"], got["old"], got["empty"]) == (["card:median"], ["card:ulnar"], ["test:r_knee"], ["card:radial"], ["card:tibial"])
    now = page.review_items()
    assert now["card:median"]["ok"] and now["card:ulnar"]["fix"].startswith("Как надо") and not now["card:radial"]["ok"] and "А если лежит?" in (tmp_path / "q.md").read_text(encoding="utf-8")
    changed = {**page.TEXT, "median": (*page.TEXT["median"][:7], "x")}
    monkeypatch.setattr(page, "TEXT", {**changed, "median": ("Другой", *changed["median"][1:])})
    assert not page.review_items()["card:median"]["ok"]          # the text was changed after the check


def test_cases_written_without_seeing_the_rules():
    """The first run on the frozen rules gave 56 of 60 (docs/increment181_report.md); this guards the rules after the corrections."""
    from assess_nerve_cases import assess

    r = assess(json.loads((ROOT / "scripts/nerve_cases.json").read_text(encoding="utf-8")))
    assert len(r) == 60 and sum(x["first"] for x in r) >= 59 and all(x["warned"] for x in r if x["urgent"])
