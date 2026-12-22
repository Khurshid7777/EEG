"""Shadow-pilot runner (docs/pilot_runbook.md): batch analysis of a folder, blinded doctor form, report.

    python scripts/pilot_run.py run    INPUT_DIR WORK_DIR [--timeout 3600]
    python scripts/pilot_run.py report WORK_DIR CONCLUSIONS.csv

WORK_DIR/results/<pseudonym>/   system output (de-identified, local protocol only) - doctors must not open it during the study
WORK_DIR/id_map.csv             pseudonym <-> file name; stays inside the clinic
WORK_DIR/doctor_form.html       blinded form (no system results)
Not a clinical decision tool.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = {".edf", ".bdf"}


def find_records(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXT)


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
    data = {"study": hashlib.sha256(str(work.resolve()).encode()).hexdigest()[:12],
            "records": [{"id": i, "file": f, "age_years": (ages or {}).get(f, "")} for f, i in sorted(ids.items(), key=lambda kv: kv[1])]}
    js = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    (work / "doctor_form.html").write_text((HERE / "pilot_form.html").read_text(encoding="utf-8").replace("/*DATA*/null", js), encoding="utf-8")


def load_ages(inp: Path) -> dict[str, str]:
    """Optional INPUT_DIR/ages.csv (columns file,age_years): the system's thresholds depend on age."""
    f = inp / "ages.csv"
    if not f.exists():
        return {}
    with open(f, newline="", encoding="utf-8-sig") as fh:
        return {r["file"].strip(): r["age_years"].strip() for r in csv.DictReader(fh) if (r.get("age_years") or "").strip()}


def analyze_one(src: Path, out: Path, timeout: float, age: str | None = None) -> str | None:
    """Run the CLI in its own process (a crash or a huge record cannot take the batch down). Returns an error text or None."""
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    cmd = [sys.executable, "-m", "neurolens.cli", "analyze", str(src), "--out", str(out), "--deidentify", "--provider", "deterministic",
           "--setting", "routine"]   # the pilot includes routine EEG only: without it records >= 45 min get no normal/abnormal verdict
    if age:
        cmd += ["--age", str(float(age))]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return f"timeout after {timeout:.0f} s"
    if p.returncode != 0 or not (out / "result.json").exists():
        tail = (p.stderr or p.stdout or "").strip().splitlines()
        return f"exit {p.returncode}: {tail[-1] if tail else 'no output'}"
    return None


def run(inp: Path, work: Path, timeout: float) -> int:
    files = find_records(inp)
    if not files:
        print("no .edf/.bdf files in", inp)
        return 1
    (work / "results").mkdir(parents=True, exist_ok=True)
    ids = assign(work, files)
    ages = load_ages(inp)
    write_form(work, ids, ages)
    status_f = work / "status.json"
    status = json.loads(status_f.read_text(encoding="utf-8")) if status_f.exists() else {}
    for n, f in enumerate(files, 1):
        pid = ids[f]
        out = work / "results" / pid
        if (out / "result.json").exists() and status.get(pid, {}).get("ok"):
            print(f"[{n}/{len(files)}] {pid} already done")
            continue
        t = time.monotonic()
        err = analyze_one(inp / f, out, timeout, ages.get(f))
        status[pid] = {"ok": err is None, "seconds": round(time.monotonic() - t, 1), "error": err}
        status_f.write_text(json.dumps(status, indent=1), encoding="utf-8")
        print(f"[{n}/{len(files)}] {pid} {'ok' if err is None else 'FAILED'} {status[pid]['seconds']} s", flush=True)
    bad = [p for p, s in status.items() if not s["ok"]]
    print(f"done: {len(status) - len(bad)} processed, {len(bad)} failed (see {status_f})")
    print("doctor form:", work / "doctor_form.html")
    return 0


def report(work: Path, ref_csv: Path) -> int:
    status = json.loads((work / "status.json").read_text(encoding="utf-8"))
    with open(ref_csv, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:                     # processing time comes from the run, not from the doctor
        r["processing_s"] = status.get(r["id"], {}).get("seconds", "")
    joined = work / "reference_joined.csv"
    with open(joined, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["id", "conclusion"])
        w.writeheader()
        w.writerows(rows)
    subprocess.run([sys.executable, str(HERE / "pilot_collect.py"), str(work / "results"), str(joined), str(work / "report.md"),
                    "--json", str(work / "report.json")], check=True)
    subprocess.run([sys.executable, str(HERE / "quality_panel.py"), str(work / "results"), str(work / "quality.html")], check=True)
    failed = [p for p, s in status.items() if not s["ok"]]
    if failed:
        with open(work / "report.md", "a", encoding="utf-8") as fh:
            fh.write(f"\nНе обработано системой: {', '.join(sorted(failed))}\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("input", type=Path)
    r.add_argument("work", type=Path)
    r.add_argument("--timeout", type=float, default=3600)
    p = sub.add_parser("report")
    p.add_argument("work", type=Path)
    p.add_argument("conclusions", type=Path)
    a = ap.parse_args(argv)
    return run(a.input, a.work, a.timeout) if a.cmd == "run" else report(a.work, a.conclusions)


if __name__ == "__main__":
    sys.exit(main())
