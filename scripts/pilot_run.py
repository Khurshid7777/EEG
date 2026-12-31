"""Shadow-pilot runner (docs/pilot_runbook.md): batch analysis of a folder, blinded doctor form, report.

    python scripts/pilot_run.py run    INPUT_DIR WORK_DIR [--timeout 3600] [--jobs 1]
    python scripts/pilot_run.py report WORK_DIR CONCLUSIONS.csv

WORK_DIR/results/<pseudonym>/   system output (de-identified, local protocol only) - doctors must not open it during the study
WORK_DIR/id_map.csv             pseudonym <-> file name; stays inside the clinic
WORK_DIR/intake.csv             records not accepted and why; stays inside the clinic
WORK_DIR/doctor_form.html       blinded form (no system results)
Not a clinical decision tool.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = {".edf", ".bdf", ".trc", ".lay", ".vhdr", ".set", ".eeg"}      # what the program reads; .eeg next to .vhdr is its data, not a record
WARNINGS: dict[Path, list[str]] = {}      # what the file check only warns about
MIN_MINUTES = 10.0   # protocol section 2: shorter records are not included


def find_records(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXT
                  and not (p.suffix.lower() == ".eeg" and p.with_suffix(".vhdr").exists()))


def load_map(work: Path) -> dict[str, str]:
    f = work / "id_map.csv"
    if not f.exists():
        return {}
    with open(f, newline="", encoding="utf-8") as fh:
        return {r["file"]: r["id"] for r in csv.DictReader(fh)}


def assign(work: Path, files: list[str]) -> dict[str, str]:
    """Stable pseudonyms: a file keeps its number across runs, new files get the next one."""
    ids = load_map(work)
    for f in files:
        if f not in ids:
            ids[f] = f"P{len(ids) + 1:04d}"
    with open(work / "id_map.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "file"])
        w.writerows((i, f) for f, i in sorted(ids.items(), key=lambda kv: kv[1]))
    return ids


def write_form(work: Path, ids: dict[str, str], ages: dict[str, str] | None = None) -> None:
    sid = work / "study_id.txt"            # random: a new study in the same folder must not find the answers of the old one
    if not sid.exists():
        sid.write_text(secrets.token_hex(8), encoding="utf-8")
    data = {"study": sid.read_text(encoding="utf-8").strip(),
            "records": [{"id": i, "file": f, "age_years": (ages or {}).get(f, "")} for f, i in sorted(ids.items(), key=lambda kv: kv[1])]}
    js = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    (work / "doctor_form.html").write_text((HERE / "pilot_form.html").read_text(encoding="utf-8").replace("/*DATA*/null", js), encoding="utf-8")


def read_table(path: Path, need: str) -> list[dict[str, str]]:
    """A CSV as people really save it: commas and UTF-8, or semicolons and cp1251 (Excel with Russian settings)."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1251")
    head = text.split("\n", 1)[0]
    rows = [{(k or "").strip().lower(): v.strip() for k, v in r.items() if isinstance(v, str)}
            for r in csv.DictReader(io.StringIO(text, newline=""), delimiter=max(",;\t", key=head.count))]
    if rows and need not in rows[0]:
        raise SystemExit(f"{path.name}: нет колонки {need}. Первая строка таблицы: {head.strip()}")
    return rows


def _info(inp: Path) -> list[dict[str, str]]:
    f = inp / "ages.csv"
    return read_table(f, "file") if f.exists() else []


def load_ages(inp: Path) -> dict[str, str]:
    """Optional INPUT_DIR/ages.csv (columns file,age_years[,sedatives]): the system's thresholds depend on age."""
    return {r["file"]: re.sub(r"^(\d+),(\d+)$", r"\1.\2", r["age_years"]) for r in _info(inp) if r.get("age_years")}


def load_sedatives(inp: Path) -> dict[str, list[str]]:
    """Optional column ``sedatives``: names of the drugs, or just "да". Empty and "нет" mean none are known."""
    out = {}
    for r in _info(inp):
        said = [x.strip() for x in re.split(r"[;,+]", r.get("sedatives", "")) if x.strip()]
        said = [x for x in said if x not in ("0", "-", "—") and not re.match(r"(нет|не|без|no|not|none)\b", x.lower())]     # "не было", "без седации"
        if said:
            out[r["file"]] = ["препарат не назван" if x.lower() in ("да", "yes", "1") else x for x in said]
    return out


def load_repeats(inp: Path) -> set[str]:
    """Optional column ``repeat``: another recording of a person who is already in the list."""
    return {r["file"] for r in _info(inp) if r.get("repeat") and not re.match(r"(нет|не|no|0|-|—)\b|^[0—-]$", r["repeat"].lower())}


def digest(path: Path) -> str:
    """Of the record with its data files: the text header of two BrainVision recordings can be the same."""
    h = hashlib.sha256(path.read_bytes())
    for p in sorted(path.parent.glob(glob.escape(path.stem) + ".*")):
        if p != path and p.suffix.lower() in (".eeg", ".dat", ".fdt"):
            h.update(p.read_bytes())
    return h.hexdigest()


def cut_short(path: Path) -> bool:
    """The EDF/BDF header promises more data than the file holds (interrupted copy or export). The reader itself does not notice."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(256)
            ns, blocks, size = int(head[252:256]), int(head[236:244]), int(head[184:192])
            fh.seek(256 + ns * 216)
            samples = sum(int(fh.read(8)) for _ in range(ns))
    except ValueError:
        return False                                         # not a readable header: the file check says so
    return blocks > 0 and path.stat().st_size < size + blocks * samples * (3 if path.suffix.lower() == ".bdf" else 2)


def file_problems(path: Path, age: str | None) -> list[str]:
    """Why the record must not enter the pilot (empty: accepted). Same limits as `neurolens file-check`, plus the protocol's."""
    try:
        if age is not None:
            float(age)
    except ValueError:
        return ["возраст записан не числом: исправьте ages.csv и запустите ещё раз"]          # the cell is not quoted: this text goes into the report
    from neurolens.layer1_ingest.file_check import check_recording

    try:
        rep = check_recording(path)
    except Exception as exc:  # noqa: BLE001 - one odd file must not stop the batch
        return [f"файл не читается ({type(exc).__name__})"]
    bad = [c.message_ru for c in rep.checks if c.status == "reject"]
    WARNINGS[path] = [c.message_ru for c in rep.checks if c.status == "warning" and c.name in ("amplitude_units", "pauses", "export_filters")]
    minutes = rep.summary.get("duration_min")
    if minutes is not None and minutes < MIN_MINUTES:
        bad.append(f"запись {minutes:g} мин: короче 10 минут, по протоколу не включается")
    if minutes is not None and path.suffix.lower() in (".edf", ".bdf") and cut_short(path):
        bad.append("файл обрезан: данных меньше, чем указано в заголовке; скопируйте или экспортируйте заново")
    return bad


def intake(inp: Path, files: list[str], ids: dict[str, str], ages: dict[str, str], done: set[str], digests: dict[str, str], min_age: float | None) -> dict[str, str]:
    """File -> reason, for every record that is not analysed. A copy of an earlier record is not a second patient."""
    first, why = {}, {f: "повторная запись того же человека" for f in load_repeats(inp) if f in files}
    for f in files:
        if min_age is not None and f not in why:
            if f not in ages:
                why[f] = "возраст не указан: впишите его в ages.csv и запустите ещё раз"
            elif re.fullmatch(r"\d+(\.\d+)?", ages[f]) and float(ages[f]) < min_age:
                why[f] = f"возраст меньше {min_age:g} лет: по условиям не включается"
    for f in sorted(files, key=ids.get):
        h = digests[f]
        if f in why:
            continue
        if h in first and f not in done:
            why[f] = f"копия записи {ids[first[h]]}"
        first.setdefault(h, f)
    for f in files:                                          # one at a time: pyedflib is not thread-safe, files read together get mixed
        if f not in why and f not in done and (bad := file_problems(inp / f, ages.get(f))):
            why[f] = "; ".join(bad)
    return why


def analyze_one(src: Path, out: Path, timeout: float, age: str | None = None, sedatives: list[str] | None = None, setting: str | None = "routine", prior: Path | None = None) -> str | None:
    """Run the CLI in its own process (a crash or a huge record cannot take the batch down). Returns an error text or None."""
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.setdefault("OMP_NUM_THREADS", "1")   # records run side by side (--jobs), one core each
    cmd = [sys.executable, "-X", "utf8", "-m", "neurolens.cli", "analyze", str(src), "--out", str(out), "--deidentify", "--provider", "deterministic"]
    if setting:
        cmd += ["--setting", setting]   # the pilot includes routine EEG only: without it records >= 45 min get no normal/abnormal verdict
    if age:
        cmd += ["--age", str(float(age))]
    if prior:                 # increment 196: result.json of the earlier recording, only for the reading list
        cmd += ["--prior", str(prior)]
    for drug in sedatives or []:
        cmd += ["--sedative", drug]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return f"timeout after {timeout:.0f} s"
    if p.returncode != 0 or not (out / "result.json").exists():
        tail = (p.stderr or p.stdout or "").strip().splitlines()
        return f"exit {p.returncode}: {tail[-1] if tail else 'no output'}"
    return None


def run(inp: Path, work: Path, timeout: float, jobs: int = 1, min_age: float | None = None) -> int:
    files = find_records(inp)
    if not files:
        print("no EEG files in", inp)
        return 1
    (work / "results").mkdir(parents=True, exist_ok=True)
    ids = assign(work, files)
    ages, drugs = load_ages(inp), load_sedatives(inp)
    status_f = work / "status.json"
    status = json.loads(status_f.read_text(encoding="utf-8")) if status_f.exists() else {}
    digests = {f: digest(inp / f) for f in files}
    used = {f: {"digest": digests[f], "age": ages.get(f), "sedatives": drugs.get(f, [])} for f in files}

    def one(f):
        t = time.monotonic()
        err = analyze_one(inp / f, work / "results" / ids[f], timeout, ages.get(f), **({"sedatives": drugs[f]} if f in drugs else {}))
        return {"ok": err is None, "seconds": round(time.monotonic() - t, 1), "error": err, "used": used[f]}

    done = {f for f in files if (work / "results" / ids[f] / "result.json").exists() and status.get(ids[f], {}).get("ok")
            and status[ids[f]].get("used") == used[f]}          # a corrected age or a file exported again is analysed again
    if done:
        print(f"{len(done)} of {len(files)} already done")
    refused = intake(inp, files, ids, ages, done, digests, min_age)
    done -= set(refused)
    for f in files:                                             # an answer to the earlier version of a record must not stay
        if f not in done:
            shutil.rmtree(work / "results" / ids[f], ignore_errors=True)
    status = {p: s for p, s in status.items() if s["ok"] or p in {ids[f] for f in files}}      # refused earlier and taken away
    status.update({ids[f]: {"ok": False, "seconds": 0.0, "error": w, "refused": True} for f, w in refused.items()})
    status_f.write_text(json.dumps(status, indent=1), encoding="utf-8")
    notes = [(ids[f], f, w) for f, w in refused.items()] + [("", f, "есть в ages.csv, но такого файла нет") for f in ages if f not in files]
    notes += [(ids[f], f, "возраст не указан: проанализирована без порогов по возрасту") for f in files if f not in ages and f not in refused]
    notes += [(ids[f], f, "принята; " + w) for f in files if f not in refused for w in WARNINGS.get(inp / f, [])]
    with open(work / "intake.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "file", "problem"])
        w.writerows(sorted(notes))
    for i, f, w in sorted(notes):
        print(f"  ! {i or '-'} {f}: {w}")
    here = set(files)
    form = {f: i for f, i in ids.items() if f not in refused and (f in here or status.get(i, {}).get("ok"))}
    known = {f: s["used"]["age"] for f, i in ids.items() if (s := status.get(i)) and s.get("used") and s["used"]["age"]}
    write_form(work, form, {**known, **ages})
    todo = [f for f in files if f not in done and f not in refused]
    with ThreadPoolExecutor(jobs) as ex:
        running = {ex.submit(one, f): ids[f] for f in todo}
        for n, job in enumerate(as_completed(running), 1):
            pid = running[job]
            status[pid] = job.result()
            status_f.write_text(json.dumps(status, indent=1), encoding="utf-8")
            print(f"[{n}/{len(todo)}] {pid} {'ok' if status[pid]['ok'] else 'FAILED'} {status[pid]['seconds']} s", flush=True)
    bad = [p for p, s in status.items() if not s["ok"] and not s.get("refused")]
    print(f"done: {sum(s['ok'] for s in status.values())} processed, {len(refused)} not accepted (see {work / 'intake.csv'}), {len(bad)} failed (see {status_f})")
    print("doctor form:", work / "doctor_form.html")
    return 0


def report(work: Path, ref_csv: Path) -> int:
    status = json.loads((work / "status.json").read_text(encoding="utf-8"))
    rows = read_table(ref_csv, "id")
    seen = [r["id"] for r in rows]
    if twice := sorted({i for i in seen if seen.count(i) > 1}):
        raise SystemExit(f"{ref_csv.name}: номер встречается больше одного раза: {', '.join(twice)}. Оставьте по одной строке на запись.")
    if alien := [i for i in seen if i not in status]:
        raise SystemExit(f"{ref_csv.name}: таких номеров нет в этой проверке: {', '.join(alien)}")
    for r in rows:                     # processing time comes from the run, not from the doctor
        r["processing_s"] = status.get(r["id"], {}).get("seconds", "")
        r["age_years"] = r.get("age_years") or (status[r["id"]].get("used") or {}).get("age") or ""
    joined = work / "reference_joined.csv"
    with open(joined, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["id", "conclusion"])
        w.writeheader()
        w.writerows(rows)
    subprocess.run([sys.executable, "-X", "utf8", str(HERE / "pilot_collect.py"), str(work / "results"), str(joined), str(work / "report.md"),
                    "--json", str(work / "report.json")], check=True)
    subprocess.run([sys.executable, "-X", "utf8", str(HERE / "quality_panel.py"), str(work / "results"), str(work / "quality.html")], check=True)
    refused = {p: s["error"] for p, s in sorted(status.items()) if s.get("refused")}
    if refused:
        with open(work / "report.md", "a", encoding="utf-8") as fh:
            fh.write(refused_text(refused))
    failed = [p for p, s in status.items() if not s["ok"] and not s.get("refused")]
    if failed:
        with open(work / "report.md", "a", encoding="utf-8") as fh:
            fh.write(f"\nНе обработано системой: {', '.join(sorted(failed))}\n")
    return 0


def refused_text(refused: dict) -> str:
    """Records not accepted, gathered by the reason; the length of each recording is left out."""
    why: dict[str, list[str]] = {}
    for p, w in refused.items():
        why.setdefault(re.sub(r"запись [\d.]+ мин: ", "запись ", str(w)), []).append(p)
    return f"\n## Не приняты: {len(refused)}\n" + "".join(f"- {w} ({len(l)}): {', '.join(l)}\n" for w, l in sorted(why.items(), key=lambda x: -len(x[1])))


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):                  # a Windows console may not know Cyrillic
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("input", type=Path)
    r.add_argument("work", type=Path)
    r.add_argument("--timeout", type=float, default=3600)
    r.add_argument("--jobs", type=int, default=1, help="records analysed at the same time (one processor core each)")
    r.add_argument("--min-age", type=float, default=18, help="younger people and records without an age are not accepted; 0 switches the rule off")
    p = sub.add_parser("report")
    p.add_argument("work", type=Path)
    p.add_argument("conclusions", type=Path)
    a = ap.parse_args(argv)
    return run(a.input, a.work, a.timeout, a.jobs, a.min_age or None) if a.cmd == "run" else report(a.work, a.conclusions)


if __name__ == "__main__":
    sys.exit(main())
