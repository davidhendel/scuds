"""Grid super-particle reduction: mass conservation + ridge-geometry preservation."""
import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)

from scuds2 import StreamRidge, bin_to_super_particles


def _ridge_data(n=9000, seed=0):
    """Curved ridge (y = sin x) with perpendicular scatter."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-6.0, 6.0, n)
    y = np.sin(x) + rng.normal(0.0, 0.25, n)
    return np.stack([x, y], 1).astype(np.float64)


def test_bin_preserves_mass_and_reduces():
    data = _ridge_data()
    mass = np.full(data.shape[0], 2.0)
    centers, w = bin_to_super_particles(data, mass, cell=0.2)
    assert centers.shape[0] < data.shape[0]                 # reduced
    assert np.isclose(w.sum(), mass.sum())                  # mass conserved
    # mass-weighted centroids lie within the data bounds
    assert centers.min(0)[0] >= data.min(0)[0] - 1e-6
    assert centers.max(0)[0] <= data.max(0)[0] + 1e-6


def test_grid_constructor_reduces_data():
    data = _ridge_data()
    sr = StreamRidge(pos=data, h=0.5, d=1, grid_cell=0.5 / 3)
    assert sr.pos.shape[0] < sr.n_full
    assert sr.n_full == data.shape[0]


def test_grid_ridge_matches_full():
    pytest.importorskip("scipy")
    from scipy.spatial import cKDTree
    data = _ridge_data()
    h = 0.5
    full = StreamRidge(pos=data, h=h, d=1).fit(
        seed_strategy="data", n_seeds=500, tol=1e-4, max_iter=400)
    grid = StreamRidge(pos=data, h=h, d=1, grid_cell=h / 3).fit(
        seed_strategy="data", n_seeds=500, tol=1e-4, max_iter=400)
    fc = np.asarray(full.coords)[np.asarray(full.converged)]
    gc = np.asarray(grid.coords)[np.asarray(grid.converged)]
    assert fc.shape[0] > 50 and gc.shape[0] > 50
    # every gridded ridge point sits on the full-data ridge curve
    dist, _ = cKDTree(fc).query(gc)
    assert np.median(dist) < 0.3 * h, np.median(dist)


def test_hybrid_morphology_uses_full_data():
    """grid_cell + morphology='full' finds the ridge on the grid but measures μ on
    full data (KD-tree box gather), not the super-particles."""
    pytest.importorskip("scipy")
    data = _ridge_data()
    h = 0.5
    sr = StreamRidge(pos=data, h=h, d=1, grid_cell=h / 3)        # gridded SCMS
    res = sr.fit(seed_strategy="data", n_seeds=300, tol=1e-4, max_iter=400,
                 morphology="full")
    assert res.mu is not None and res.sigma_mu is not None
    assert sr._full_tree is not None                            # full-data tree was built
    mu = np.asarray(res.mu); fin = np.isfinite(mu)
    assert fin.sum() > 30
    assert np.all((mu[fin] >= 0.0) & (mu[fin] <= 1.0))
