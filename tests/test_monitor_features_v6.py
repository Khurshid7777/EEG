"""Increment 191: features of the new monitor model: the wave regularity of every electrode and a second look without the loudest one."""
import numpy as np

from neurolens.layer4_detect import ml_ictal as M


def raw(n=400, ch=19, seed=5):
    r = np.random.default_rng(seed)
    rho = r.uniform(0.2, 0.6, (n, ch))
    rho[:7] = np.nan
    return {"rms": 10 * np.exp(r.normal(0, 0.15, (n, ch))), "conc": r.random((n, ch)), "domf": r.uniform(1, 12, (n, ch)),
            "relpow": {b: r.random((n, ch)) for b in ("delta", "theta", "alpha", "beta", "gamma")}, "rho": rho}


def stream(d, step):
    s, out, n = M.StreamingFeaturizerV6(1.3), [], len(d["rms"])
    for a in range(0, n, step):
        b = slice(a, a + step)
        out.append(s.push(d["rms"][b], d["conc"][b], d["domf"][b], {k: v[b] for k, v in d["relpow"].items()}, d["rho"][b]))
    return np.vstack(out)


def col(X, name):
    return X[:, M.FEATURE_NAMES_V6.index(name)]


def test_every_portion_size_gives_the_same_and_nothing_looks_ahead():
    d = raw()
    whole = stream(d, 400)
    assert whole.shape == (400, len(M.FEATURE_NAMES_V6)) and len(set(M.FEATURE_NAMES_V6)) == len(M.FEATURE_NAMES_V6)
    for step in (1, 5, 30):
        assert np.allclose(whole, stream(d, step), equal_nan=True, atol=1e-9)
    e = raw()
    e["rms"][300:] *= 9
    e["rho"][300:] = 0.99
    assert np.allclose(stream(e, 5)[:300], whole[:300], equal_nan=True, atol=1e-9)


def test_the_old_features_are_inside_unchanged():
    d = raw()
    old = M.StreamingFeaturizer(1.3).push(d["rms"], d["conc"], d["domf"], d["relpow"])
    assert np.allclose(stream(d, 5)[:, :23], old, atol=1e-9)


def test_one_bad_electrode_moves_the_old_part_but_not_the_second_look():
    d, bad = raw(), raw()
    bad["rms"][200:230, 4] *= 12
    bad["conc"][200:230, 4] = 0.95
    bad["rho"][200:230, 4] = 0.95
    a, b, t = stream(d, 5), stream(bad, 5), slice(210, 230)
    assert (col(b, "z_top3")[t] - col(a, "z_top3")[t]).mean() > 0.6
    assert abs(col(b, "w_z_top3")[t] - col(a, "w_z_top3")[t]).mean() < 0.15 and abs(col(b, "w_rho_top3")[t] - col(a, "w_rho_top3")[t]).mean() < 0.05


def test_few_electrodes_do_not_break_it():
    assert np.isfinite(stream(raw(60, 2), 5)[20:]).all()
