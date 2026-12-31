"""Go through the clinic folder the way a clinic does (CI, Windows): both .bat files, Russian names, a table saved by Excel.

    python scripts/check_windows_bundle.py BUNDLE_DIR
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_pilot_run import _edf  # noqa: E402

b = Path(sys.argv[1]).resolve()
net = subprocess.run([str(b / "python" / "python.exe"), "-c", "import socket; socket.create_connection(('github.com', 443), 5)"], capture_output=True)
assert net.returncode != 0, "the network is open: this run would not show that the folder works without it"
assert (b / "technician_memo_ru.docx").exists()
assert len((b / "VERSION.txt").read_text().strip()) == 40
for name, fs in (("Иванов запись 1.edf", 200), ("Петрова.edf", 250)):
    _edf(b / "records" / "x.edf", fs=fs)
    (b / "records" / "x.edf").rename(b / "records" / name)
(b / "records" / "ages.csv").write_bytes("file;age_years;sedatives\r\nИванов запись 1.edf;45;диазепам\r\nПетрова.edf;30;нет\r\n".encode("cp1251"))


def bat(name: str) -> None:
    p = subprocess.run(["cmd", "/c", str(b / name)], stdin=subprocess.DEVNULL, capture_output=True, timeout=900)
    print(p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace"))


bat("1_run.bat")
status = json.loads((b / "work" / "status.json").read_text(encoding="utf-8"))
assert len(status) == 2 and all(s["ok"] for s in status.values()), status
for pid in status:
    assert all((b / "work" / "results" / pid / f).exists() for f in ("result.json", "case.html", "report.pdf"))
(b / "work" / "conclusions.csv").write_bytes("id;conclusion;age_years;device;epileptiform;seizure\r\nP0001;normal;45;A;0;0\r\nP0002;normal;30;A;0;0\r\n".encode("cp1251"))
bat("2_report.bat")
report = (b / "work" / "report.md").read_text(encoding="utf-8")
assert "2 нормальных" in report and "Иванов" not in report and (b / "work" / "quality.html").exists()
print("bundle works")
