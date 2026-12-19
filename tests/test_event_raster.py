"""Increment 140 (docs/preregistration_increment140.md): the event raster is page-side; counts and clicks are checked in Chromium (see the
pre-registration results).  Here: the markup and the data it relies on are present."""
import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.outputs.regional_view import build_view, render_html

CH = list(STANDARD_1020)


def test_page_has_raster_and_event_data():
    x = np.random.default_rng(0).standard_normal((19, 100 * 120)) * 8
    ev = [{"code": "spike", "t_start": 10.0, "t_end": 10.4, "confidence": 0.8, "channels": ["T3"]},
          {"code": "spike", "t_start": 70.0, "t_end": 70.4, "confidence": 0.3, "channels": []}]
    v = build_view(x, CH, 100.0, {"events": ev})
    assert [e["t0"] for e in v["events"]] == [10.0, 70.0]
    h = render_html(v)
    for k in ("rscard", "drawRaster", "rasterData", "Растр событий", "Hodisalar rastri", "min-width:0"):
        assert k in h
