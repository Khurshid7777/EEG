"""Increment 141 (docs/preregistration_increment141.md): the event-in-context card is page-side; behaviour is checked in Chromium (results in the pre-registration)."""
import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.outputs.regional_view import build_view, render_html

CH = list(STANDARD_1020)


def test_page_has_context_card_and_event_channels():
    x = np.random.default_rng(0).standard_normal((19, 100 * 120)) * 8
    ev = [{"code": "focal_slowing", "t_start": 30.0, "t_end": 50.0, "confidence": 0.8, "channels": ["T3", "F7"]}]
    v = build_view(x, CH, 100.0, {"events": ev})
    assert sorted(w["ch"] for w in v["events"][0]["where"]) == ["F7", "T3"]
    assert v["raw"] and any(s["t0"] <= 30.0 < s["t0"] + s["n"] / v["raw"]["fs"] for s in v["raw"]["segments"])       # the event is covered by raw data
    h = render_html(v)
    for k in ("cxcard", "drawContext", "selectEvent", "Событие в контексте", "Hodisa konteksti"):
        assert k in h
