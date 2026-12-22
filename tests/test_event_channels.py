"""Real result events keep channels under localization (contracts.events.Event), not at the top level."""
import numpy as np

from neurolens.contracts.events import Event, Localization
from neurolens.outputs.export_events import write_events_tsv
from neurolens.outputs.regional_view import build_view


def _result():
    e = Event(code="spike", label_ru="Спайк", label_uz="Spike", group="ied", localization=Localization(channels=["T3"]),
              t_start=12.0, t_end=12.1, confidence=0.8)
    return {"events": [e.model_dump(mode="json")]}


def test_view_and_tsv_keep_the_channels(tmp_path):
    ch = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
    x = 5 * np.random.default_rng(0).standard_normal((len(ch), 200 * 60))
    v = build_view(x, ch, 200.0, _result())
    assert v["events"][0]["channels"] == ["T3"]
    assert v["events"][0]["where"] == [{"ch": "T3", "region": "temporal", "side": "L"}]
    assert "T3" in write_events_tsv(_result(), tmp_path / "events.tsv").read_text(encoding="utf-8")
