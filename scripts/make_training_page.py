"""The training example of the case page for the reviewing physician: two invented marks, no patient (increment 224).

    python scripts/make_training_page.py OUT.html"""
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from neurolens.outputs.case_page import write_case  # noqa: E402
from neurolens.pipeline.config_loader import load_configs  # noqa: E402
from test_case_model import event, result  # noqa: E402

if __name__ == "__main__":
    r = result(events=[event("focal_slowing", ch=("O1",), group="background", t=200.0), event("spike", ch=("T4",), t=640.0)], age=45)
    r["recording"]["channel_names"] = "Fp1 Fp2 F3 F4 F7 F8 Fz C3 C4 Cz T3 T4 T5 T6 P3 P4 Pz O1 O2".split()
    r["report"]["impression"] = {"ru": "Учебный пример с придуманными отметками, не запись больного.", "uz": "O‘quv misoli, belgilar o‘ylab topilgan, bemor yozuvi emas.",
                                 "en": "A training example with invented marks, not a patient recording."}
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(write_case(tmp, r, None, load_configs().thresholds), sys.argv[1])
