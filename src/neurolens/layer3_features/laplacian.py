"""Spherical-spline surface Laplacian (current source density) for the 10-20 electrodes (increment 99).

Perrin et al. 1989: unit sphere, m = 4, N = 7 Legendre terms, regularisation lambda = 1e-5.  Geometry from
``configs/electrodes/coords_10_20.yaml``: polar angle = 90 deg * min(1, radius), azimuth = atan2(y, x).  The operator maps the
potentials of the *good* electrodes to the CSD at all electrodes (units: uV per unit-sphere^2).  Scalp mapping aid, not source localisation.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml
from scipy.special import eval_legendre

_ROOT = Path(__file__).resolve().parents[3]
M_ORDER, N_TERMS, LAMBDA = 4, 7, 1e-5


@lru_cache(maxsize=1)
def _coords() -> dict[str, tuple[float, float]]:
    d = yaml.safe_load((_ROOT / "configs/electrodes/coords_10_20.yaml").read_text())["positions"]
    return {k: (float(v[0]), float(v[1])) for k, v in d.items()}


def sphere_xyz(names: Sequence[str]) -> np.ndarray:
    pos = _coords()
    out = []
    for n in names:
        x, y = pos[n]
        r = min(1.0, float(np.hypot(x, y)))
        th, ph = np.deg2rad(90.0 * r), np.arctan2(y, x)
        out.append([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    return np.array(out)


def _gh(cos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cos = np.clip(cos, -1.0, 1.0)
    g = np.zeros_like(cos)
    h = np.zeros_like(cos)
    for n in range(1, N_TERMS + 1):
        p = eval_legendre(n, cos)
        g += (2 * n + 1) / (n * (n + 1)) ** M_ORDER * p
        h += -(2 * n + 1) / (n * (n + 1)) ** (M_ORDER - 1) * p
    return g / (4 * np.pi), h / (4 * np.pi)


def laplacian_operator(names: tuple[str, ...], good: tuple[bool, ...]) -> np.ndarray:
    """(n_all x n_good) matrix: CSD at every electrode from the potentials of the good ones (10-20 geometry)."""
    return _operator(sphere_xyz(names), good)


def _operator(xyz: np.ndarray, good: tuple[bool, ...]) -> np.ndarray:
    return _operator_cached(np.ascontiguousarray(xyz, float).tobytes(), xyz.shape[0], good)


@lru_cache(maxsize=256)
def _operator_cached(xyz_bytes: bytes, n: int, good: tuple[bool, ...]) -> np.ndarray:
    xyz = np.frombuffer(xyz_bytes, float).reshape(n, 3)
    g, h = _gh(xyz @ xyz.T)
    gi = np.flatnonzero(np.array(good))
    if gi.size < 4:
        raise ValueError("fewer than 4 good electrodes for the surface Laplacian")
    ginv = np.linalg.inv(g[np.ix_(gi, gi)] + LAMBDA * np.eye(gi.size))
    one = np.ones(gi.size)
    k = ginv - np.outer(ginv @ one, one @ ginv) / (one @ ginv @ one)
    return h[:, gi] @ k


def load_template_xyz(path: str | Path | None = None) -> np.ndarray:
    """Electrode positions of the ds003775 64-channel template (EEGLAB .xyz: idx x y z label), normalised to the unit sphere."""
    path = Path(path) if path else _ROOT / "configs/electrodes/ds003775_biosemi64_template.xyz"
    a = np.loadtxt(path, usecols=(1, 2, 3))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def surface_laplacian(x: np.ndarray, names: Sequence[str], good: Sequence[bool] | None = None, xyz: np.ndarray | None = None) -> np.ndarray:
    """CSD of a (channels x samples) block; ``good`` marks electrodes used to fit the spline (default: all).
    ``xyz`` (n x 3, unit sphere) overrides the 10-20 geometry (dense montages, increment 100)."""
    good = tuple(bool(v) for v in (good if good is not None else [True] * len(names)))
    op = _operator(xyz, good) if xyz is not None else laplacian_operator(tuple(names), good)
    return op @ np.asarray(x, float)[np.array(good)]
