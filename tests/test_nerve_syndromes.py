"""Increment 228: illnesses with a drawing. The drawing must show what the text says."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_line as line  # noqa: E402
from nerve_conditions import CONDITIONS  # noqa: E402
from nerve_syndromes import SYNDROMES, data  # noqa: E402

node = pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
BY = {s["draw"]["kind"]: s for s in SYNDROMES}


def traces(draw):
    run = "const S=require(process.argv[1]+'/nerve_syn.js');console.log(JSON.stringify(S.synTraces(JSON.parse(process.argv[2]))))"
    p = subprocess.run(["node", "-e", run, str(ROOT / "scripts"), json.dumps(draw)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-500:]
    return json.loads(p.stdout)


def rate(y, hz, lo, hi):
    """How often the picture repeats: the shortest shift at which it looks almost like itself again."""
    y = np.array(y)[int(lo * hz):int(hi * hz)]
    y = y - y.mean()
    lags = np.arange(int(.1 * hz), int(1.5 * hz))
    r = np.array([np.corrcoef(y[k:], y[:-k])[0, 1] for k in lags])
    k = next(i for i in range(1, len(r) - 1) if r[i] >= r[i - 1] and r[i] >= r[i + 1] and r[i] > .85 * r.max())
    return hz / lags[k]


def test_every_card_is_complete_new_and_without_treatment():
    names = [s["name"] for s in SYNDROMES]
    assert len(set(names)) == 24 and not set(names) & {c[0] for c in CONDITIONS}
    for s in SYNDROMES:
        assert all(s[k] for k in ("where", "onset", "typical", "proof", "eeg", "enmg", "twin", "src", "draw")), s["name"]
        assert set(s["line"]) <= set(line.NAMES) and (s["line"] or "Функциональные" in s["name"]) and isinstance(s["urgent"], bool)
    text = json.dumps(SYNDROMES, ensure_ascii=False).lower()
    assert not re.search(r"\b(мг|доза|принимать|назнач|вальпро|ацикловир|иммуноглобулин|прогноз|умира|смерт)", text)


def test_what_cannot_wait_is_marked():
    u = {s["name"] for s in SYNDROMES if s["urgent"]}
    assert u == {"Приступ без судорог, который не кончается", "Герпетический энцефалит", "Печёночная энцефалопатия", "Болезнь Крейтцфельдта-Якоба",
                 "Спазмы младенцев (синдром Веста)", "Энцефалит с антителами к NMDA-рецепторам", "Нехватка витамина B12: спинной мозг и нервы", "Инфаркт спинного мозга", "Неврит зрительного нерва", "Спинальная мышечная атрофия"}
    for s in SYNDROMES:
        if "пилепси" in s["name"] or "Леннокса" in s["name"] or "приступы" in s["name"]:
            assert "скорая" in s["alert"], s["name"]


def test_an_unopened_source_is_not_called_read():
    d = data()
    assert all(x["url"].startswith("https://") for s in d for x in s["src"])
    assert {x["url"] for s in d for x in s["src"] if x["read"]} == {f"https://pmc.ncbi.nlm.nih.gov/articles/{i}" for i in ("PMC11097769", "PMC8821909", "PMC8285036")}


@node
def test_the_rhythm_on_the_drawing_is_the_rhythm_in_the_text():
    for kind, ch, lo, hi in (("sw", "Лоб слева", 2.2, 6.3), ("tri", "Лоб слева", 0, 8), ("psw", "Центр слева", 0, 8), ("lpd", "Висок слева", 0, 8), ("temporal", "Висок слева", 4, 8)):
        t = traces(BY[kind]["draw"])
        y = next(x["y"] for x in t["rows"] if x["name"] == ch)
        assert abs(rate(y, t["hz"], lo, hi) - BY[kind]["draw"]["hz"]) < .25, (kind, rate(y, t["hz"], lo, hi))


@node
def test_one_sided_illnesses_are_drawn_on_one_side():
    for kind, ch in (("lpd", "Висок"), ("ct", "Центр"), ("temporal", "Висок")):
        t = {x["name"]: x for x in traces(BY[kind]["draw"])["rows"]}
        assert np.ptp(t[ch + " слева"]["y"]) > 2 * np.ptp(t[ch + " справа"]["y"]), kind
        assert t[ch + " слева"]["hot"] and not t[ch + " справа"]["hot"]
    for kind in ("sw", "poly", "psw", "tri"):
        t = {x["name"]: x for x in traces(BY[kind]["draw"])["rows"]}
        assert .6 < np.ptp(t["Лоб слева"]["y"]) / np.ptp(t["Лоб справа"]["y"]) < 1.6, kind


@node
def test_triphasic_waves_are_larger_in_front():
    t = {x["name"]: x for x in traces(BY["tri"]["draw"])["rows"]}
    assert np.ptp(t["Лоб слева"]["y"]) > 1.5 * np.ptp(t["Затылок слева"]["y"])


@node
def test_the_answers_of_the_muscle_are_drawn_as_described():
    def sizes(k):
        t = traces(BY[k]["draw"])
        out = []
        for x in t["rows"]:
            y = np.array(x["y"])
            on = np.flatnonzero(np.abs(y) > .05 * np.abs(y).max())
            out.append((y.max(), (on[-1] - on[0]) / t["hz"] * 1000))
        return out
    (a, _), (b, _) = sizes("lems")
    assert b / a >= 2, "grows by 100 % or more"
    wrist, elbow, arm = sizes("block")
    assert elbow[0] / wrist[0] > .8 and arm[0] / wrist[0] < .5
    ok, ill = sizes("icu")
    assert ill[0] < .4 * ok[0] and ill[1] > 1.4 * ok[1]


@node
def test_myotonic_discharge_waxes_and_wanes():
    t = traces(BY["myot"]["draw"])
    y = np.abs(np.array(t["rows"][0]["y"]))
    n = len(y) // 12
    env = np.array([y[i * n:(i + 1) * n].max() for i in range(12)])
    turns = np.sum(np.diff(np.sign(np.diff(env))) != 0)
    assert env.max() > 2.5 * env.min() and turns >= 2


def test_the_page_says_the_drawing_is_not_a_recording():
    ui = (ROOT / "scripts/nerve_syn_ui.js").read_text(encoding="utf-8")
    assert "не запись" in ui and "Врач эту карточку не проверял" in ui and "только выдержка" in ui


# ---- after the review by another model (increment 228)
def test_every_card_says_when_not_to_wait():
    words = {"Синдром Ламберта-Итона": "дышать", "Миотоническая дистрофия": "Обморок", "Слабость после реанимации": "с одной стороны", "Детские абсансы": "скорая", "Мультифокальная моторная невропатия": "не исключает",
             "Болезнь Крейтцфельдта-Якоба": "энцефалит", "Печёночная энцефалопатия": "КТ головы", "Герпетический энцефалит": "Жара в начале может не быть", "Роландическая эпилепсия": "не ждать"}
    by = {s["name"]: s for s in SYNDROMES}
    for s in SYNDROMES:
        assert s["alert"], s["name"]
    for k, w in words.items():
        assert w in by[k]["alert"], k


@node
def test_the_slow_wave_goes_the_same_way_as_the_spike():
    """Spike and wave are both negative; the first drawing had the wave upside down."""
    for kind in ("sw", "poly"):
        d = BY[kind]["draw"]
        t = traces(d)
        y = np.array(next(x["y"] for x in t["rows"] if x["name"] == "Лоб слева"))
        one = y[int((d["from"] + 1 / d["hz"]) * t["hz"]):int((d["from"] + 2 / d["hz"]) * t["hz"])]
        wave = one[int(.55 * len(one)):int(.85 * len(one))]
        assert one.min() < 0 and wave.max() < 0, kind


@node
def test_the_silent_seizure_starts_in_one_place_spreads_and_slows():
    d = traces(BY["ncse"]["draw"])
    t = {x["name"]: np.array(x["y"]) for x in d["rows"]}
    hz = d["hz"]
    early = lambda c: np.ptp(t[c][:hz])  # noqa: E731
    late = lambda c: np.ptp(t[c][6 * hz:])  # noqa: E731
    assert early("Висок слева") > 2 * early("Висок справа") and late("Висок справа") > 2 * early("Висок справа")
    assert rate(t["Висок слева"], hz, 0, 3) > rate(t["Висок слева"], hz, 5, 8) + .3


@node
def test_between_the_discharges_the_background_is_slow():
    t = traces(BY["psw"]["draw"])
    y = np.array(t["rows"][0]["y"])
    f = np.fft.rfftfreq(len(y), 1 / t["hz"])
    p = np.abs(np.fft.rfft(y - y.mean())) ** 2
    assert p[(f > .2) & (f < .9)].sum() > .05 * p[(f > .2) & (f < 20)].sum()


# ---- increment 230
def rows(kind):
    d = traces(BY[kind]["draw"])
    return d["hz"], {x["name"]: np.array(x["y"]) for x in d["rows"]}


@node
def test_the_second_part_is_drawn_as_it_is_told():
    hz, t = rows("ssw")
    assert abs(rate(t["Лоб слева"], hz, 1.5, 6.5) - 2) < .15
    hz, t = rows("hyps")
    hz0, calm = rows("pnes")
    assert np.ptp(t["Центр слева"]) > 4 * np.ptp(calm["Затылок слева"]), "very high"
    assert abs(np.corrcoef(t["Лоб слева"], t["Затылок справа"])[0, 1]) < .4, "and disorderly"
    f = np.fft.rfftfreq(len(calm["Затылок слева"]), 1 / hz0)
    p = np.abs(np.fft.rfft(calm["Затылок слева"])) ** 2
    assert 8.5 < f[(f > 3) & (f < 30)][p[(f > 3) & (f < 30)].argmax()] < 11, "the usual rhythm is kept"
    hz, t = rows("edb")
    f = np.fft.rfftfreq(len(t["Лоб слева"]), 1 / hz)
    p = np.abs(np.fft.rfft(t["Лоб слева"])) ** 2
    assert abs(rate(t["Лоб слева"], hz, 0, 8) - 2) < .2 and p[(f > 18) & (f < 30)].sum() > 5 * p[(f > 32) & (f < 50)].sum()


@node
def test_tremors_differ_by_rest_and_posture():
    hz, et = rows("et")
    hz2, pd = rows("pd")
    assert np.ptp(et["Рука лежит"]) < .25 * np.ptp(et["Рука вытянута"]) and abs(rate(np.abs(et["Рука вытянута"]), hz, 0, 4) - 7) < .4
    assert abs(rate(np.abs(pd["Рука лежит"]), hz2, 0, 4) - 5) < .3
    first, last = pd["Рука вытянута"][int(.3 * hz2):int(1.5 * hz2)], pd["Рука вытянута"][int(3 * hz2):]
    assert np.ptp(first) < .3 * np.ptp(last), "it comes back after a pause"


@node
def test_answers_of_nerve_cord_and_eye_are_drawn_as_told():
    hz, t = rows("syr")
    ok, ill, sense = t.values()
    assert ill.max() < .4 * ok.max() and sense.max() > .5 * ok.max()
    for kind, late in (("b12", 5), ("vep", 15)):
        hz, t = rows(kind)
        a, b = (np.argmax(y) / hz * 1000 for y in t.values())
        assert b - a >= late, kind
    hz, t = rows("vep")
    assert abs(np.argmax(list(t.values())[0]) / hz * 1000 - 100) < 4
    hz, t = rows("sma")
    a, b = t.values()
    assert np.ptp(b) > 3 * np.ptp(a)
    hz, t = rows("mep")
    a, b = t.values()
    assert np.ptp(b) < .1 * np.ptp(a)
    hz, t = rows("myo")
    eeg, emg = t.values()
    lag = (np.flatnonzero(np.abs(emg) > .3 * np.abs(emg).max())[0] - np.argmax(eeg)) / hz * 1000
    assert 15 <= lag <= 40 and np.argmax(eeg) < np.argmin(eeg), "positive first, then negative"


def test_the_remarks_on_the_second_part_are_kept():
    by = {s["name"]: s for s in SYNDROMES}
    words = {"Неврит зрительного нерва": ("за секунды или минуты: скорая", "Ослепли оба глаза: срочно"), "Корковый миоклонус": ("после остановки сердца: срочная ЭЭГ", "потеря памяти"), "Энцефалит с антителами к NMDA-рецепторам": ("дыхание", "Герпетический"),
             "Инфаркт спинного мозга": ("руки и ноги",), "Эссенциальное дрожание": ("скорая", "Вильсона"), "Спазмы младенцев (синдром Веста)": ("в тот же день",), "Нехватка витамина B12: спинной мозг и нервы": ("срочная МРТ",)}
    for k, ws in words.items():
        assert all(w in by[k]["alert"] for w in ws), k
    text = json.dumps(SYNDROMES, ensure_ascii=False)
    assert "необратим" not in text and "не отменяют" not in text, "no outlook and no advice on drugs"
    for k in ("b12", "vep"):
        assert "вверх означает плюс" in BY[k]["cap"]


@node
def test_the_background_of_the_second_part():
    hz, slow = rows("ssw")
    hz2, calm = rows("sw")
    assert np.ptp(slow["Центр слева"][:hz]) > 2 * np.ptp(calm["Центр слева"][:hz2]), "the record is slowed between the discharges too"
    hz, hyp = rows("hyps")
    assert np.ptp(hyp["Центр слева"]) > 1.5 * np.ptp(calm["Лоб слева"])
