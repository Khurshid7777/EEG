"""Build the unzip-and-run folder for a clinic computer with Windows (increment 173). Runs on Windows (CI): one dependency has to be compiled.

    python scripts/build_windows_bundle.py OUT_DIR

OUT_DIR/python   Python itself with the pinned libraries, nothing is installed into the system
OUT_DIR/app      the program
OUT_DIR/records  the clinic puts copies of its recordings here
OUT_DIR/work     results; stay in the clinic
"""
from __future__ import annotations

import io
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("pilot_run.py", "pilot_collect.py", "quality_panel.py", "pilot_form.html")
BAT = '@echo off\r\nchcp 65001 >nul\r\ncd /d "%~dp0"\r\npython\\python.exe -X utf8 app\\scripts\\pilot_run.py {args}\r\npause\r\n'


def main(out: Path) -> None:
    v, tag = platform.python_version(), f"python{sys.version_info[0]}{sys.version_info[1]}"
    py, app = out / "python", out / "app"
    with urllib.request.urlopen(f"https://www.python.org/ftp/python/{v}/python-{v}-embed-amd64.zip", timeout=120) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(py)
    (py / f"{tag}._pth").write_text(f"{tag}.zip\n.\nLib\\site-packages\n..\\app\\src\n..\\app\\scripts\n", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(py / "Lib" / "site-packages"), "-r", str(ROOT / "requirements.lock")], check=True)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")
    for d in ("src", "configs", "schemas"):
        shutil.copytree(ROOT / d, app / d, ignore=skip)
    (app / "scripts").mkdir()
    for f in SCRIPTS:
        shutil.copy(ROOT / "scripts" / f, app / "scripts" / f)
    shutil.copy(ROOT / "docs" / "clinic_windows_ru.txt", out / "README_RU.txt")
    shutil.copy(ROOT / "docs" / "technician_memo_ru.docx", out / "technician_memo_ru.docx")
    (out / "VERSION.txt").write_text(os.environ.get("GITHUB_SHA", "unknown") + "\n", encoding="utf-8")     # written into the pre-registration before the hand-over
    for d in ("records", "work"):
        (out / d).mkdir()
    (out / "records" / "ages.csv").write_text("file;age_years;sedatives;repeat\n", encoding="utf-8-sig")
    (out / "1_run.bat").write_bytes(BAT.format(args="run records work --jobs 2").encode())
    (out / "2_report.bat").write_bytes(BAT.format(args="report work work\\conclusions.csv").encode())


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
