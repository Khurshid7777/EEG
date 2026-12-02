import numpy as np

from neurolens.layer3_features.state_change import change_series, detect_state_changes, features_from_series, robust_z


def _step(n=120, at=60, jump=3.0, nf=12, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((nf, n)) * 0.3
    F[:, at:] += jump * rng.choice([-1.0, 1.0], size=(nf, 1))
    return F


def test_detects_a_single_step_at_the_right_place():
    F = _step()
    r = detect_state_changes(F, np.zeros(120, bool), theta=1.0)
    ts = [b["t"] for b in r["boundaries"]]
    assert r["valid"] and len(ts) == 1 and abs(ts[0] - 60) <= 1 and r["boundaries"][0]["D"] > 0.8


def test_no_boundary_on_stationary_noise_and_min_separation():
    rng = np.random.default_rng(1)
    F = rng.standard_normal((12, 300))
    assert detect_state_changes(F, np.zeros(300, bool), theta=1.5)["boundaries"] == []
    F = _step(at=40); F[:, 50:] += 3.0                                                        # two steps 10 windows apart
    ts = [b["t"] for b in detect_state_changes(F, np.zeros(120, bool), theta=1.0)["boundaries"]]
    assert all(b - a >= 6 for a, b in zip(ts, ts[1:])) and len(ts) == 2


def test_artefact_windows_are_interpolated_not_detected():
    F = _step(at=80, jump=3.0); art = np.zeros(120, bool)
    F[:, 30:33] += 40.0; art[30:33] = True                                                    # an artefact burst that must not become a boundary
    ts = [b["t"] for b in detect_state_changes(F, art, theta=1.0)["boundaries"]]
    assert ts and all(abs(t - 80) <= 1 for t in ts)
    assert detect_state_changes(F, np.ones(120, bool), theta=1.0)["valid"] is False           # mostly artefact -> no detection


def test_change_series_is_scale_free_after_robust_z():
    F = _step()
    a = change_series(robust_z(F)); b = change_series(robust_z(F * 7.0 + 3.0))
    assert np.nanmax(np.abs(a - b)) < 1e-6


def test_features_from_regional_series_shape():
    from neurolens.layer3_features.regional import STANDARD_1020, regional_series
    rng = np.random.default_rng(2)
    x = 5 * rng.standard_normal((len(STANDARD_1020), int(200 * 100)))
    s = regional_series(x, list(STANDARD_1020), 200.0, win_s=10.0)
    F, art, names = features_from_series(s)
    assert F.shape == (40, 10) and art.shape == (10,) and names[0].endswith(":delta") and np.isfinite(F).all()


def test_view_carries_the_neutral_change_indicator_only_for_10s_windows():
    from neurolens.layer3_features.regional import STANDARD_1020
    from neurolens.outputs.regional_view import build_view, render_html
    rng = np.random.default_rng(5)
    fs = 200.0
    x = 5 * rng.standard_normal((len(STANDARD_1020), int(fs * 300)))
    x[:, int(fs * 150):] *= 3.0                                                               # broadband amplitude step at 150 s
    v = build_view(x, list(STANDARD_1020), fs, {})
    ch = v["change"]
    assert ch and ch["theta"] == 1.0 and len(ch["D"]) == v["series"]["n_windows"] and any(abs(t * 10 - 150) <= 20 for t in ch["boundaries"])
    html = render_html(v)
    assert "V.change" in html and "НЕ определение смены состояния" in html
    long_ = build_view(np.tile(x, (1, 14)), list(STANDARD_1020), fs, {})                      # 70 min -> windows lengthened -> no indicator
    assert long_["series"]["win_s"] == 10.0 or long_["change"] is None
