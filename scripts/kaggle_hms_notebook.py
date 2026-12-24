"""Increment 158: one notebook for Kaggle with the detector inside it (code, thresholds, model as a base64 archive).

    python scripts/kaggle_hms_notebook.py OUT.ipynb      # the same bytes every time

The archive holds only what scripts/assess_periodic_hms.py imports. ``pyedflib`` is not needed there (no EDF files) and is replaced
by an empty module.
"""
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("contracts", "layer1_ingest", "layer2_preprocess", "layer3_features", "layer4_detect")
CONFIGS = ("filters.yaml", "thresholds.yaml", "models/periodic_shape_gbm_v2.json")


def archive() -> bytes:
    files = {"src/pyedflib.py": b'"""Stands in for pyedflib: there are no EDF files on Kaggle."""\n', "src/neurolens/__init__.py": (ROOT / "src/neurolens/__init__.py").read_bytes(),
             "scripts/assess_periodic_hms.py": (ROOT / "scripts/assess_periodic_hms.py").read_bytes()}
    for p in PACKAGES:
        files.update({str(f.relative_to(ROOT)): f.read_bytes() for f in (ROOT / "src/neurolens" / p).rglob("*.py")})
    files.update({f"configs/{c}": (ROOT / "configs" / c).read_bytes() for c in CONFIGS})
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(files):
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), files[name], zipfile.ZIP_DEFLATED)
    return b.getvalue()


INTRO = """# NeuroLens: проверка детектора периодических разрядов на HMS

1. Справа **Add Input** → найдите конкурс **HMS - Harmful Brain Activity Classification** → плюс. Правила конкурса должны быть приняты.
2. Вверху **Save Version** → **Save & Run All (Commit)** → **Save**. Вкладку можно закрыть.
3. Когда закончится, откройте версию, вкладка **Output**, скачайте **hms_summary.json**. Отправлять нужно только этот файл.

`hms_details.jsonl` не отправляйте и не публикуйте: в нём разметка конкурса. Блокнот должен оставаться закрытым (Private)."""

UNPACK = '''import base64, glob, hashlib, io, os, subprocess, sys, zipfile
ARCHIVE = "{data}"
raw = base64.b64decode(ARCHIVE)
assert hashlib.sha256(raw).hexdigest() == "{sha}", "Архив повреждён: загрузите блокнот заново"
CODE, OUT = os.environ.get("HMS_CODE", "/tmp/neurolens"), os.environ.get("HMS_OUT", "/kaggle/working")
zipfile.ZipFile(io.BytesIO(raw)).extractall(CODE)
found = [os.path.dirname(p) for q in os.environ.get("HMS_IN", "/kaggle/input").split() for d in ("", "*/", "*/*/", "*/*/*/") for p in glob.glob(f"{{q}}/{{d}}train.csv")
         if os.path.isdir(os.path.join(os.path.dirname(p), "train_eegs"))]
if not found:
    raise SystemExit("Данные конкурса не подключены. Справа: Add Input, найдите HMS - Harmful Brain Activity Classification, нажмите плюс и запустите снова.")
DATA = found[0]
def step(kind):
    env = {{**os.environ, "PYTHONPATH": CODE + "/src", "NEUROLENS_ROOT": CODE, "NEUROLENS_ARCHIVE": hashlib.sha256(raw).hexdigest(), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore"}}
    p = subprocess.Popen([sys.executable, "-u", CODE + "/scripts/assess_periodic_hms.py", kind, DATA, OUT], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in p.stdout:
        print(line, end="")
        tail = (tail + [line])[-30:]
    if p.wait():
        raise SystemExit("Остановлено с ошибкой. Пришлите текст выше.")
print("Данные:", DATA)'''


def notebook() -> dict:
    raw = archive()
    code = lambda s, n: {"cell_type": "code", "id": f"c{n}", "metadata": {}, "execution_count": None, "outputs": [], "source": s}  # noqa: E731
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                             "language_info": {"name": "python"}},
            "cells": [{"cell_type": "markdown", "id": "c0", "metadata": {}, "source": INTRO},
                      code(UNPACK.format(data=base64.b64encode(raw).decode(), sha=hashlib.sha256(raw).hexdigest()), 1),
                      code('step("check")      # около минуты: формат данных', 2), code('step("run")        # полный прогон', 3),
                      code('print(open(OUT + "/hms_summary.json").read())', 4)]}


if __name__ == "__main__":
    text = json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n"
    Path(sys.argv[1]).write_text(text, encoding="utf-8")
    print(len(text), "bytes, sha256", hashlib.sha256(text.encode()).hexdigest(), "archive", hashlib.sha256(archive()).hexdigest())
