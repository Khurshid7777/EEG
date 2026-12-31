"""Reading list of a folder (increment 187): analyses every recording and writes one page with what was found in each and why.

    python scripts/review_queue.py INPUT_DIR WORK_DIR [--jobs 2]

INPUT_DIR/ages.csv (optional): file, age_years, sedatives, urgent (да = the clinic itself calls it urgent),
                               prior (the earlier recording of the same person, a file of the same folder)
WORK_DIR/queue.html stays in the clinic: file names are in it. Not for the blind study: there the doctor must not see results first.
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_run import _info, analyze_one, assign, cut_short, digest, find_records, load_ages, load_sedatives  # noqa: E402

ORDERED = False     # condition O1 of docs/preregistration_increment187.md was not met: by file name, no claim about who goes first


def _number(age: str | None) -> str | None:
    try:
        return str(float(age)) if age else None
    except ValueError:
        return None


def earlier(files: list[str], table: list[dict]) -> tuple[dict[str, str], dict[str, str]]:
    """({file: its earlier recording}, {file: why the named one cannot be used})"""
    short, prior, bad = {}, {}, {}
    for f in files:
        short.setdefault(str(Path(f).with_suffix("")).lower(), []).append(f)
    for r in table:
        f, said = r.get("file"), r.get("prior", "").replace("\\", "/")
        if f not in files or not said:
            continue
        near = [q for q in files if q.lower() == said.lower()] or short.get(said.lower(), [])
        if len(near) != 1:
            bad[f] = f"прошлой записи «{said}» " + ("нет в папке" if not near else "соответствует несколько файлов")
        elif near[0] == f:
            bad[f] = "в таблице запись указана как прошлая на саму себя"
        else:
            prior[f] = near[0]
    for f in list(prior):                                           # a names b, b names a
        seen, q = [f], prior.get(f)
        while q and q not in seen:
            seen.append(q)
            q = prior.get(q)
        if q:
            for x in seen[seen.index(q):]:
                bad[x] = "в таблице прошлые записи указаны по кругу"
                prior.pop(x, None)
    return prior, bad


def run(inp: Path, work: Path, jobs: int = 1, timeout: float = 3600) -> int:
    from neurolens.outputs.review_queue import place, render, sort_rows
    from neurolens.pipeline.config_loader import load_configs

    files = find_records(inp)
    if not files:
        print("no EEG files in", inp)
        return 1
    if (work / "study_id.txt").exists():
        raise SystemExit("Это папка слепой проверки: врач не должен видеть ответы программы до своего заключения. Укажите другую папку для очереди.")
    (work / "results").mkdir(parents=True, exist_ok=True)
    ids, ages, drugs = assign(work, files), load_ages(inp), load_sedatives(inp)
    urgent = {r["file"] for r in _info(inp) if re.match(r"(да|yes|1|\+|срочно)", r.get("urgent", "").lower())}
    store = work / "queue_status.json"
    status = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    prior, bad_prior = earlier(files, _info(inp))
    used = {f: [digest(inp / f), _number(ages.get(f)), drugs.get(f, [])] for f in files}
    alone = {f: list(u) for f, u in used.items()}
    for f, p in prior.items():
        used[f] = [*used[f], ids[p], alone[p]]                      # another earlier recording, or a new version of it: compare again
    todo = [f for f in files if status.get(f, {}).get("used") != used[f] or status[f].get("error") or not (work / "results" / ids[f] / "result.json").exists()]

    def one(f):
        out = work / "results" / ids[f]
        shutil.rmtree(out, ignore_errors=True)                      # nothing of an earlier version of the file may stay
        return {"used": used[f], "error": analyze_one(inp / f, out, timeout, _number(ages.get(f)), drugs.get(f), setting=None, prior=ready(f))}

    def ready(f):
        p = prior.get(f)
        r = work / "results" / ids[p] / "result.json" if p else None
        return r if r and not (status.get(p) or {}).get("error") and r.exists() else None

    def depth(f):
        return 1 + depth(prior[f]) if f in prior else 0
    n = 0
    with ThreadPoolExecutor(jobs) as pool:
        for d in sorted({depth(f) for f in todo}):                  # earlier recordings first
            running = {pool.submit(one, f): f for f in todo if depth(f) == d}
            for job in as_completed(running):
                n += 1
                status[running[job]] = job.result()
                store.write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"[{n}/{len(todo)}] {running[job]}: {status[running[job]]['error'] or 'ok'}", flush=True)
    thresholds, rows = load_configs().thresholds, []
    for f in files:
        folder, bad = f"results/{ids[f]}", status[f]["error"]
        result = None if bad else json.loads((work / folder / "result.json").read_text(encoding="utf-8"))
        r = place(result, thresholds, "программа не смогла прочитать или разобрать файл" if bad else None, f in urgent)
        if ages.get(f) and not _number(ages[f]):
            r["why"].append("возраст в таблице записан не числом")
        if Path(f).suffix.lower() in (".edf", ".bdf") and cut_short(inp / f):
            r["why"].append("файл обрезан: данных меньше, чем указано в заголовке")
            r["group"] = min(r["group"], 2)
        if f in prior:
            r["why"].append(f"сравнена с прошлой записью: {prior[f]}" if ready(f) else f"прошлая запись {prior[f]} не разобрана, сравнения нет")
        elif f in bad_prior:
            r["why"].append(bad_prior[f] + ", сравнения нет")
        page = next((p for p in ("case.html", "protocol.txt") if (work / folder / p).exists()), None)
        rows.append({"file": f, "age": ages.get(f), "href": f"{folder}/{page}" if page and not bad else None, **r})
    rows += [{"file": f, **place(None, thresholds, "есть в таблице, но самого файла в папке нет", f in urgent)} for f in {r["file"] for r in _info(inp) if r.get("file")} - set(files)]
    key = work / "queue_id.txt"
    if not key.exists():
        key.write_text(secrets.token_hex(8), encoding="utf-8")
    (work / "queue.html").write_text(render(sort_rows(rows), key.read_text(encoding="utf-8"), ORDERED), encoding="utf-8")
    print("queue:", work / "queue.html")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    sys.exit(run(a.input, a.work, a.jobs, a.timeout))
