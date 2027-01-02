"""What the physician wrote on a sheet against what the page says (increment 215).

    python scripts/compare_doctor_sheets.py blank 4 FILE.csv       a table to copy the physician's words into; our answers are not shown there
    python scripts/compare_doctor_sheets.py report 4 FILE.csv      what to repair, the dangerous first

First copy the words («ответ врача», «срочно»: да / нет), then look at our answer and write «совпало»: да, нет, частично or ?.
The files stay outside the repository or in data/, which git does not take."""
import csv
import json
import sys
from pathlib import Path

import nerve_auto as auto
import nerve_cord as cord
import nerve_doctor_sheet as s1
import nerve_doctor_sheet2 as s2
import nerve_doctor_sheet3 as s3
import nerve_doctor_sheet4 as s4
import nerve_doctor_sheet5 as s5
import nerve_doctor_sheet6 as s6
import nerve_doctor_sheet7 as s7
import nerve_ear as ear
import nerve_enmg as enmg
import nerve_vessels as ves
import nerve_whole as whole
from assess_urgent_alarms import warnings

ROOT = Path(__file__).resolve().parents[1]
FILES = {1: "nerve_doctor_sheet_ru.docx", 2: "nerve_doctor_sheet2_ru.docx", 3: "nerve_doctor_sheet3_ru.docx", 4: "nerve_doctor_sheet4_ru.docx", 5: "nerve_doctor_sheet5_ru.docx", 6: "nerve_doctor_sheet6_ru.docx", 7: "nerve_doctor_sheet7_ru.docx"}
HEAD = ["код", "вопрос", "ответ врача", "срочно", "совпало", "замечание"]
VERDICT = {"да", "нет", "частично", "?"}
# docs/increment197_report.md and increment199_report.md, written before any answer
CORD = ["половина справа, T6", "середина, C5–T1", "передняя часть, T10", "задние столбы, T10 или выше", "конус"]
SKIN = ["локтевой нерв слева", "наружный кожный нерв бедра справа", "мозг слева или многие нервы", "многие нервы"]
ARTERY = ["средняя мозговая слева, нижняя ветвь", "передняя справа", "задняя слева", "задняя нижняя мозжечковая или позвоночная слева"]
FRAMES = ["моргание", "ритм покоя с закрытыми глазами", "приступ", "разряд"]


def items(n: int) -> list[dict]:
    """Every question of the sheet: code, question, our answer, and whether we call it urgent (None: urgency is not asked)."""
    out = []
    add = lambda code, q, a, urgent=None: out.append({"код": code, "вопрос": q, "наш ответ": a, "срочно у нас": urgent})  # noqa: E731
    rules = lambda letter, rows: [add(f"{letter}{i}", q, a) for i, (q, a) in enumerate(rows, 1)]  # noqa: E731
    if n == 1:
        c = {x["id"]: x for x in json.loads((ROOT / "scripts/nerve_cases.json").read_text(encoding="utf-8"))}
        for i, (k, w) in enumerate(zip(s1.CASES, warnings([c[k]["marks"] for k in s1.CASES])), 1):
            add(str(i), c[k]["story"], f"{c[k]['place']}: {c[k]['disease']}", bool(w))
        rules("С", [(a, "срочно") for a, _ in s1.URGENT])
        rules("П", [(a, b) for a, b, _, _ in s1.RULES])
    elif n == 2:
        for i, (x, a) in enumerate(zip(s2.CORD_CASES, CORD), 1):
            add(f"К{i}", x["story"], a, cord.PRESETS[x["preset"]]["urgent"])
        for i, (x, a) in enumerate(zip(s2.ARTERY_CASES, ARTERY), 1):
            add(f"А{i}", x["story"], a + "; сначала скорая, ЭЭГ не ждать")
        rules("Н", [(f"рисунок онемения {i}", a) for i, a in enumerate(SKIN, 1)])
        rules("М", [(p["name"], p["clue"]) for p in cord.PRESETS.values()])
        rules("Б", [(a["name"], a["clue"]) for a in ves.ARTERIES.values()])
        rules("Э", [(x, "верно") for x in s2.SEIZURE])
    elif n == 3:
        for i, x in enumerate(s3.CASES, 1):
            add(f"Случай {i}", x["story"], x["answer"], bool(x.get("urgent")))
        rules("К", [(f"кривая {i}", a) for i, (_, a) in enumerate(s3.CURVES, 1)])
        rules("П", [(x["rule"], x["source"]) for x in enmg.CRITERIA])
        rules("Т", [(a, b) for a, b in enmg.TEXT.values()])
    elif n == 5:
        for i, (k, t) in enumerate(s5.DRAWINGS, 1):
            add(f"Р{i}", t, s5.BY[k]["name"], s5.BY[k]["urgent"])
        for i, c in enumerate(s5.people(), 1):
            add(f"У{i}", c["story"], "участок: " + s5.line.STATIONS[c["station"]].lower())
        for i, s in enumerate(s5.SYNDROMES, 1):
            add(f"Б{i}", s["name"], s["alert"], s["urgent"])
        rules("В", [(x, "верно") for x in [*s5.line.PAIRS.values(), *(t["text"] for t in s5.line.TIME.values())]])
    elif n == 6:
        for i, (c, r) in enumerate(zip(s6.people(), s6.page(s6.people())), 1):
            add(f"С{i}", c["story"], s6.ev.EVENTS[c["event"]].lower() + "; страница про себя: " + (", ".join(x["name"].lower() for x in r["list"]) or "не называет"), bool(r["ambulance"]))
        rules("Р", [(f"рисунок {i}", s6.ev.EVENTS[k]) for i, k in enumerate(s6.PICTURES, 1)])
        rules("Н", [(x, "верно") for x in s6.warnings()])
        rules("К", [(v, s6.ev.TELL[k]) for k, v in s6.ev.EVENTS.items()])
    elif n == 7:
        for i, (c, r) in enumerate(zip(s7.people(), s7.page(s7.people())), 1):
            add(f"С{i}", c["story"], s7.kid.EVENTS[c["event"]].lower() + "; " + (r["red"] or r["soon"] or ["срочного нет"])[0], bool(r["red"]))
        rules("Р", [(f"рисунок {i}", s7.kid.EVENTS[k]) for i, k in enumerate(s7.PICTURES, 1)])
        rules("Н", [(x, "верно") for x in s7.warnings()[0]])
        rules("В", [(x, "верно") for x in s7.warnings()[1]])
        rules("К", [(v, s7.kid.TELL[k]) for k, v in s7.kid.EVENTS.items()])
    else:
        st = s4.stories()
        for i, (x, w) in enumerate(zip(st, warnings([x["marks"] for x in st])), 1):
            add(f"А{i}", x["story"], "помощь сегодня: " + ("да" if w else "нет"), bool(w))
        for i, x in enumerate(s4.EARS, 1):
            add(f"Запись {i}", x["story"], x["answer"], bool(x.get("urgent")))
        people = whole.people()
        for i, k in enumerate(s4.WHOLE, 1):
            add(f"Человек {i}", " ".join(s4.results(people[k])), people[k]["main"] or "места нет", bool(people[k].get("urgent")))
        rules("Ф", [(f"кадр {i}", a) for i, a in enumerate(FRAMES, 1)])
        for i, x in enumerate(s4.PULSE, 1):
            add(f"Проба {i}", x["story"], x["answer"], bool(x.get("urgent")))
        rules("С", s4.WARNINGS)
        rules("П", [(x["rule"], x["source"]) for x in ear.CRITERIA])
        rules("Т", list(ear.TEXT.values()))
        rules("Д", [(x["rule"], x["source"]) for x in auto.CRITERIA])
        rules("В", list(auto.TEXT.values()))
    return out


def write(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, HEAD, delimiter=";", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def blank(n: int, path: Path) -> None:
    p = Path(path).resolve()
    if p.is_relative_to(ROOT) and not p.is_relative_to(ROOT / "data"):
        raise SystemExit("Ответы врача не кладут в проект: выберите папку вне его или data/.")
    write([{"код": r["код"], "вопрос": r["вопрос"]} for r in items(n)], p)


def compare(n: int, path: Path) -> dict:
    ours = {r["код"]: r for r in items(n)}
    out = {"missed": [], "wrong": [], "extra": [], "partly": [], "unsure": [], "answered": 0, "agree": 0, "blank": 0}
    for r in csv.DictReader(Path(path).open(encoding="utf-8-sig"), delimiter=";"):
        a, v, u = (str(r.get(k) or "").strip().lower() for k in ("ответ врача", "совпало", "срочно"))
        if r["код"] not in ours:
            raise SystemExit(f"{r['код']}: такого вопроса в листе {n} нет")
        if v and not a:
            raise SystemExit(f"{r['код']}: сначала слова врача, потом «совпало»")
        if not a:
            out["blank"] += 1
            continue
        if v not in VERDICT or u not in ("", "да", "нет"):
            raise SystemExit(f"{r['код']}: «совпало» — да, нет, частично или ?; «срочно» — да или нет")
        o = ours[r["код"]]
        row = {**o, **{k: str(r.get(k) or "").strip() for k in ("ответ врача", "срочно", "совпало", "замечание")}}
        out["answered"] += 1
        # urgency is judged apart from the place and comes first
        side = "missed" if u == "да" and o["срочно у нас"] is False else "extra" if u == "нет" and o["срочно у нас"] else ""
        if side:
            out[side].append(row)
        elif v != "да":
            out[{"нет": "wrong", "частично": "partly", "?": "unsure"}[v]].append(row)
        if v == "да" and not side:
            out["agree"] += 1
    return out


def report(n: int, path: Path) -> str:
    r = compare(n, path)
    t = [f"# Лист {n}: ответы врача и наши", "", f"Отвечено {r['answered']} из {r['answered'] + r['blank']}. Полностью совпало {r['agree']}.", ""]
    for k, name in (("missed", "1. Врач считает срочным, страница молчит. Исправить до следующего показа"), ("wrong", "2. Не совпало по сути"), ("extra", "3. Страница тревожит, врач нет"), ("partly", "4. Совпало частично"), ("unsure", "5. Врач не уверен: спросить второго врача")):
        t += [f"## {name}: {len(r[k])}", ""]
        t += [f"- **{x['код']}.** {' '.join(x['вопрос'].split())[:220]}\n  - Врач: {x['ответ врача']}" + (f" (срочно: {x['срочно']})" if x["срочно"] else "") + f"\n  - Мы: {x['наш ответ']}" + ("" if x["срочно у нас"] is None else f" (срочно: {'да' if x['срочно у нас'] else 'нет'})") + (f"\n  - Замечание: {x['замечание']}" if x["замечание"] else "") for x in r[k]]
        t.append("")
    t.append("Один врач точность не измеряет: это поиск грубых ошибок. Где врач не согласен, сначала ищем источник, потом меняем правило.")
    return "\n".join(t)


if __name__ == "__main__":
    what, n, path = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    blank(n, path) if what == "blank" else print(report(n, path))
