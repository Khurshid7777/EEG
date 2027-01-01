"""Increment 206: brainstem auditory evoked potentials. The teaching pictures were written before the rules."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_ear as ear  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
RUN = "const N=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(d.asks.map(v=>{const r=N.earRead(d.D,v);return {...r,ids:r.places.map(p=>p.id),peaks:['L','R'].map(s=>N.earPeaks(d.D,v,s))}})))"


def many(*asks):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts/nerve_ear.js")], capture_output=True, text=True, input=json.dumps({"D": ear.data(), "asks": asks}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def one(**k):
    return many({**ear.HEALTHY, **{a.replace("_R", "|R").replace("_L", "|L"): v for a, v in k.items()}})[0]


def test_healthy():
    r = one()
    assert r["ids"] == [] and r["enough"] and "не исключает" in " ".join(r["notes"]) and "опухол" in " ".join(r["notes"])


def test_nerve_between_the_ear_and_the_brainstem():
    long, only_first = many({**ear.HEALTHY, "iii|R": 4.7, "v|R": 6.6}, {**ear.HEALTHY, "iii|L": 0, "v|L": 0})
    assert long["ids"] == ["nerve|R"] and only_first["ids"] == ["nerve|L"]
    assert long["places"][0]["sure"] and "brainstem|R" in long["places"][0]["refs"]


def test_upper_brainstem_and_both_parts():
    up, none, both = many({**ear.HEALTHY, "v|L": 6.7}, {**ear.HEALTHY, "v|L": 0}, {**ear.HEALTHY, "iii|R": 4.6, "v|R": 7.4})
    assert up["ids"] == none["ids"] == ["upper|L"] and both["ids"] == ["both|R"]


def test_sound_that_reaches_the_nerve_late_is_the_ear():
    r = one(i_R=2.5, iii_R=4.7, v_R=6.6)
    assert r["ids"] == ["ear|R"] and not r["places"][0]["refs"]


def test_no_response_at_all_names_no_place_in_the_brain():
    r = one(i_R=0, iii_R=0, v_R=0)
    assert r["ids"] == ["silent|R"] and not r["places"][0]["sure"] and "слух" in r["places"][0]["why"]


def test_without_the_first_peak_there_are_no_intervals():
    r = one(i_L="", iii_L=4.0, v_L=5.8)
    assert r["ids"] == [] and "первого пика" in " ".join(r["notes"])
    late = one(i_L=0, iii_L=4.6, v_L=6.7)
    assert late["ids"] == ["unclear|L"] and "слух" in late["places"][0]["why"]


def test_quiet_sound_or_unknown_loudness_spares_the_intervals_only():
    r = one(loud="", i_R=2.5, iii_R=4.7, v_R=6.6)
    # increment 218: no longer silent, but never sure: the click may simply have been quiet
    assert r["ids"] == ["ear|R"] and not r["places"][0]["sure"] and "громкост" in " ".join(r["notes"]) and "в норме" not in " ".join(r["notes"])
    assert one(loud="", iii_R=4.7, v_R=6.6)["ids"] == ["nerve|R"]


def test_cooled_body_and_children_give_no_verdict():
    a, b, c = many({**ear.HEALTHY, "cool": "yes", "v|R": 6.8}, {**ear.HEALTHY, "age": 8, "v|R": 6.8}, {**ear.HEALTHY, "age": "", "v|R": 6.8})
    assert a["ids"] == b["ids"] == c["ids"] == []
    assert "охлажд" in " ".join(a["notes"]) and "взросл" in " ".join(b["notes"]) and "возраст" in " ".join(c["notes"]).lower()


def test_difference_between_the_ears_and_a_small_fifth_peak_are_only_possible():
    a, b, c = many({**ear.HEALTHY, "v|R": 5.95, "v|L": 5.45}, {**ear.HEALTHY, "ai|R": .5, "av|R": .2}, {**ear.HEALTHY, "v|R": 5.75, "v|L": 5.5})
    assert a["ids"] == ["nerve|R"] and not a["places"][0]["sure"]
    assert b["ids"] == ["upper|R"] and not b["places"][0]["sure"] and c["ids"] == []


def test_sudden_deafness_is_urgent_even_with_normal_numbers():
    r = one(sudden="yes")
    assert r["urgent"] and "скор" in r["urgent"][0]


def test_coma_gets_no_forecast():
    t = json.dumps(ear.data(), ensure_ascii=False).lower()
    assert "прогноз" in t and "не да" in t and not any(w in t for w in ("назнач", " мг", "стероид"))


def test_impossible_order_is_refused():
    r = one(i_R=3.9, iii_R=2.0)
    assert r["ids"] == [] and "порядк" in " ".join(r["notes"])


def test_limits_come_from_the_article():
    """Sanfins 2026, table 7, two standard deviations, the wider of the two ears."""
    assert ear.LIMITS["M"][0] == {"i": 1.80, "iii": 4.14, "v": 6.05, "i_iii": 2.61, "iii_v": 2.33, "i_v": 4.52}
    assert ear.LIMITS["F"][1]["i_v"] == 4.51 and set(ear.LIMITS) == {"M", "F"}


def test_presets_say_what_they_are_called():
    P = ear.presets()
    for (k, p), r in zip(P.items(), many(*[p["v"] for p in P.values()])):
        assert r["ids"] == p["is"], (k, r["ids"])


def test_five_peaks_are_drawn_from_three_numbers():
    left, right = one(iii_R=0, v_R=0)["peaks"]
    assert [round(x["t"], 2) for x in left if x["n"] in ("I", "III", "V")] == [1.5, 3.7, 5.6] and [x["n"] for x in left] == ["I", "II", "III", "IV", "V"]
    assert [x["n"] for x in right] == ["I"]


def test_real_curves_come_later_when_the_sound_is_softer():
    d = json.loads((ROOT / "scripts/nerve_ear_samples.json").read_text())
    t = []
    for k in ("100", "80", "60", "40"):
        v, x = np.array(d["curves"][k]), np.arange(len(d["curves"][k])) * d["step_ms"]
        w = (x > 4.5) & (x < 11)
        t.append(float(x[w][v[w].argmax()]))
        assert d["listeners"][k] >= 7
    assert t == sorted(t) and t[-1] - t[0] > 1


def test_every_rule_names_its_source():
    assert len(ear.CRITERIA) >= 9 and all(c["trust"] in ("статья", "пересказ", "проверить") and c["rule"] and c["source"] for c in ear.CRITERIA)


def test_one_number_or_no_age_is_never_called_normal():
    a, b, c, d = many({"i|R": 1.5}, {"i|R": 1.5, "age": 40, "sex": "M", "loud": "yes"}, {**ear.HEALTHY, "age": ""}, {**ear.HEALTHY, "sex": ""})
    for r in (a, b, c):
        assert not r["normal"] and "Измеренное в норме" not in " ".join(r["notes"])
    assert "Мало чисел" in " ".join(b["notes"])
    assert d["normal"] and "пол" in " ".join(d["notes"]).lower()           # wider limits are taken and this is said
    assert many(ear.HEALTHY)[0]["normal"]


def test_limits_follow_the_age_and_both_ears_must_be_complete():
    young, old, half = many({**ear.HEALTHY, "i|R": 1.85}, {**ear.HEALTHY, "i|R": 1.85, "i|L": 1.85, "age": 60}, {k: v for k, v in ear.HEALTHY.items() if k not in ("iii|L", "v|L")})
    assert young["ids"] == ["ear|R"] and old["ids"] == [] and old["normal"]
    assert not half["normal"] and "Мало чисел" in " ".join(half["notes"])


# ---- increment 218: what the first blind set showed
def test_state_of_the_person_is_asked_here_too():
    ill, silent, fine = many({**ear.HEALTHY, "ill": "yes"}, {k: v for k, v in ear.HEALTHY.items() if k != "ill"}, {**ear.HEALTHY, "ill": "no"})
    assert ill["urgent"] and not ill["normal"] and not silent["normal"] and "чувствует себя сейчас" in " ".join(silent["notes"]) and fine["normal"]


def test_late_first_peak_when_loudness_is_not_confirmed():
    late = {"i|R": 2.3, "iii|R": 4.5, "v|R": 6.4}
    one_, both, equal = many({**ear.HEALTHY, **late, "loud": "no"}, {**ear.HEALTHY, **late, **{k.replace("R", "L"): v for k, v in late.items()}, "loud": "no"}, {**ear.HEALTHY, "loud": "no"})
    assert one_["ids"] == ["ear|R"] and not one_["places"][0]["sure"] and "тихий" in " ".join(one_["notes"]) and sorted(both["ids"]) == ["ear|L", "ear|R"] and equal["ids"] == []
    assert many({**ear.HEALTHY, "i|R": 1.85, "iii|R": 4.05, "v|R": 5.95, "i|L": 1.5, "sex": "M", "age": 60})[0]["ids"] == ["ear|R"]


def test_first_peak_gone_while_the_rest_is_in_time():
    young, old = many({**ear.HEALTHY, "i|L": 0, "ai|L": 0}, {**ear.HEALTHY, "age": 75, "i|L": 0, "ai|L": 0, "i|R": 0, "ai|R": 0})
    assert young["ids"] == ["unclear|L"] and not young["places"][0]["sure"] and old["ids"] == [] and not old["normal"]


def test_only_the_first_peak_on_both_sides_is_the_brainstem():
    k = {f"{a}|{s}": 0 for a in ("iii", "v", "av") for s in "LR"}
    r, one_ = many({**ear.HEALTHY, **k}, {**ear.HEALTHY, "iii|L": 0, "v|L": 0, "av|L": 0})
    assert sorted(r["ids"]) == ["both|L", "both|R"] and not r["places"][0]["sure"] and one_["ids"] == ["nerve|L"]


def test_blind_sets_stay_as_measured_and_the_page_says_it():
    from assess_ear_panel import count, read

    for i, right, caught in ((1, 24, 3), (2, 28, 8)):
        c = json.loads((ROOT / f"scripts/nerve_ear_cases{i}.json").read_text(encoding="utf-8"))
        r = count(c, read(c))
        assert len(r["right"]) >= right and not r["falsely_normal"] and r["urgent"] - len(r["missed"]) >= caught, r
    page, ui = (ROOT / "scripts/nerve_page.html").read_text(encoding="utf-8"), (ROOT / "scripts/nerve_ear_ui.js").read_text(encoding="utf-8")
    assert "срочных замечено 8 из 10" in page and "двоится" in ui
