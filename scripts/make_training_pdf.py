"""The training example of the PDF for the reviewing physician: an invented recording, no patient (increment 239).

    python scripts/make_training_pdf.py OUT.pdf"""
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "scripts")]
from neurolens.contracts.signal import ClinicalContext  # noqa: E402
from neurolens.pipeline import Pipeline  # noqa: E402
from test_outputs_agree import head  # noqa: E402

if __name__ == "__main__":
    sig = head("left6_flat").model_copy(update={"context": ClinicalContext(
        symptoms=["слабость правой руки"], clinical_question="Учебный пример: запись придумана, это не больной")})
    p = Pipeline(provider_pref="deterministic")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(p.save_outputs(p.analyze_signal(sig), tmp)["pdf"], sys.argv[1])
