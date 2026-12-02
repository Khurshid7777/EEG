import numpy as np

from neurolens.layer3_features.laplacian import sphere_xyz, surface_laplacian
from neurolens.layer3_features.regional import STANDARD_1020, regional_series

NAMES = list(STANDARD_1020)


def test_constant_field_has_zero_csd():
    v = np.full((len(NAMES), 5), 7.0)
    assert np.abs(surface_laplacian(v, NAMES)).max() < 1e-6


def test_dipole_mode_csd_is_about_minus_two_v():
    # P_1 (cos theta) is an eigenfunction of the surface Laplacian with eigenvalue -2
    v = sphere_xyz(NAMES)[:, 2][:, None]
    csd = surface_laplacian(v, NAMES)
    ratio = (csd[:, 0] @ v[:, 0]) / (v[:, 0] @ v[:, 0])
    assert -2.7 < ratio < -1.3, ratio       # pre-registered tolerance +-35 % (19 electrodes)


def test_local_bump_gives_larger_csd_than_smooth_field():
    xyz = sphere_xyz(NAMES)
    smooth = (1.0 + 0.5 * xyz[:, 2])[:, None]                                   # gentle global gradient
    bump = np.zeros((len(NAMES), 1)); bump[NAMES.index("C3")] = 1.5               # one-electrode local peak
    assert np.abs(surface_laplacian(bump, NAMES)).max() > 3 * np.abs(surface_laplacian(smooth, NAMES)).max()


def test_bad_electrode_is_interpolated_not_used():
    rng = np.random.default_rng(0)
    v = rng.standard_normal((len(NAMES), 3))
    good = np.ones(len(NAMES), bool); good[NAMES.index("T3")] = False
    a = surface_laplacian(v, NAMES, good)
    v2 = v.copy(); v2[NAMES.index("T3")] = 1e6                                    # garbage on the bad electrode
    assert np.allclose(a, surface_laplacian(v2, NAMES, good))


def test_regional_series_laplacian_mode():
    rng = np.random.default_rng(1)
    fs = 200.0
    x = 5 * rng.standard_normal((len(NAMES), int(40 * fs)))
    s = regional_series(x, NAMES, fs, win_s=4.0, spatial="laplacian")
    assert s["reference"] == "laplacian" and s["n_windows"] == 10 and len(s["log10_abs"]["alpha"]) == len(NAMES)
    assert regional_series(x, NAMES, fs, win_s=4.0)["reference"] == "car"


def test_dense_montage_geometry_sanity():
    from neurolens.layer3_features.laplacian import load_template_xyz
    xyz = load_template_xyz()
    assert xyz.shape == (64, 3) and np.allclose(np.linalg.norm(xyz, axis=1), 1.0)
    names = [f"E{i}" for i in range(64)]
    assert np.abs(surface_laplacian(np.full((64, 3), 5.0), names, xyz=xyz)).max() < 1e-6          # constant field
    v = xyz[:, 2][:, None]                                                                          # dipole mode cos(theta)
    csd = surface_laplacian(v, names, xyz=xyz)
    ratio = (csd[:, 0] @ v[:, 0]) / (v[:, 0] @ v[:, 0])
    assert -2.5 < ratio < -1.5, ratio                                                               # pre-registered range
    good = np.ones(64, bool); good[10] = False
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 4)); y = x.copy(); y[10] = 1e6
    assert np.allclose(surface_laplacian(x, names, good, xyz), surface_laplacian(y, names, good, xyz))


def test_regional_series_with_dense_geometry():
    from neurolens.layer3_features.laplacian import load_template_xyz
    rng = np.random.default_rng(2)
    fs = 200.0
    tpl = ["Fp1", "Af7", "Af3", "F1", "F3", "F5", "F7", "Ft7", "Fc5", "Fc3", "Fc1", "C1", "C3", "C5", "T3", "Tp7", "Cp5", "Cp3", "Cp1", "P1", "P3", "P5", "T5",
           "P9", "Po7", "Po3", "O1", "Iz", "Oz", "Poz", "Pz", "Cpz", "Fpz", "Fp2", "Af8", "Af4", "Afz", "Fz", "F2", "F4", "F6", "F8", "Ft8", "Fc6", "Fc4",
           "Fc2", "Fcz", "Cz", "C2", "C4", "C6", "T4", "Tp8", "Cp6", "Cp4", "Cp2", "P2", "P4", "P6", "T6", "P10", "Po8", "Po4", "O2"]
    x = 5 * rng.standard_normal((64, int(24 * fs)))
    s = regional_series(x, tpl, fs, win_s=4.0, spatial="laplacian", geometry=(tpl, load_template_xyz()))
    assert s["reference"] == "laplacian" and s["n_windows"] == 6 and len(s["channels"]) == 19


def test_min_win_s_allows_two_second_windows_and_keeps_default():
    rng = np.random.default_rng(3)
    fs = 200.0
    x = 5 * rng.standard_normal((len(NAMES), int(20 * fs)))
    assert regional_series(x, NAMES, fs, win_s=2.0)["win_s"] == 4.0                       # default: product behaviour unchanged
    s2 = regional_series(x, NAMES, fs, win_s=2.0, min_win_s=2.0)
    assert s2["win_s"] == 2.0 and s2["n_windows"] == 10
