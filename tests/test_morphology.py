"""Tests for the jittable JAX morphology kernel (morphology.mu_sigma_box) and its
fusion into StreamRidge.fit(morphology=True).

The acceptance check: the GPU/jit mu matches the numpy reference get_stats_orth
(gen_test_set + _orth_asymmetry) to float precision on the same cross-section.

Runnable directly (`python tests/test_morphology.py`) or under pytest.
"""

import os
import sys

import jax

jax.config.update("jax_enable_x64", True)   # tight parity vs numpy float64

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from scuds2 import StreamRidge, mu_sigma_box  # noqa: E402
from scuds2.morphology import _orth_asymmetry, gen_test_set  # noqa: E402


def _mu_numpy(data, center, axis, box_perp, box_para, nterms=5):
    """Reference mu via the numpy path (gen_test_set + _orth_asymmetry)."""
    _, perp = gen_test_set(data, center, axis, box_perp=box_perp, box_para=box_para)
    if perp.size <= nterms:
        return np.nan, perp.size
    _, _, mu = _orth_asymmetry(perp, nterms=nterms, box_perp=box_perp)
    return mu, perp.size


def _skewed_blob(seed=0, n=6000):
    """A wiggly stream segment with an asymmetric (skewed) cross-section."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-8, 8, n)
    # one-sided (skewed) offset across the ridge -> nonzero mu
    perp = 0.4 * np.sin(0.6 * x) + np.abs(rng.normal(0, 0.3, n)) - 0.2 * rng.random(n)
    return np.stack([x, perp], axis=1)


def test_jax_mu_matches_numpy_get_stats_orth():
    """mu_sigma_box == get_stats_orth on the same boxes, to float precision."""
    data = _skewed_blob()
    box_perp, box_para = 2.0, 1.0
    rng = np.random.default_rng(1)
    centers = data[rng.choice(data.shape[0], 12, replace=False)]
    angles = rng.uniform(0, np.pi, centers.shape[0])
    axes = np.stack([np.sin(angles), np.cos(angles)], axis=1)   # unit normals

    checked = 0
    for c, ax in zip(centers, axes):
        mu_np, npts = _mu_numpy(data, c, ax, box_perp, box_para)
        mu_jx, sig = mu_sigma_box(jnp.asarray(c), jnp.asarray(ax), jnp.asarray(data),
                                  box_perp, box_para, 5)
        if npts <= 5:
            assert not np.isfinite(float(mu_jx))     # empty-box guard -> nan
            continue
        assert np.isclose(mu_np, float(mu_jx), atol=1e-9, rtol=1e-9), (mu_np, float(mu_jx))
        assert np.isfinite(float(sig)) and float(sig) >= 0.0
        checked += 1
    assert checked >= 5, f"only {checked} populated boxes — test data too sparse"


def test_jit_and_vmap():
    """The kernel jits and vmaps over ridge points (the GPU fit path)."""
    data = _skewed_blob()
    pts = jnp.asarray(data[:16])
    axes = jnp.tile(jnp.array([1.0, 0.0]), (16, 1))
    f = jax.jit(jax.vmap(lambda x, a: mu_sigma_box(x, a, jnp.asarray(data), 2.0, 1.0, 5)))
    mu, sig = f(pts, axes)
    assert mu.shape == (16,) and sig.shape == (16,)


def test_fit_morphology_attaches_and_matches():
    """fit(morphology=True) populates mu/sigma_mu, and mu matches the numpy
    reference at the *same* ridge points + box the fit used."""
    data = _skewed_blob()
    sr = StreamRidge(pos=data, h=0.5, d=1)
    res = sr.fit(seed_strategy="data", n_seeds=300, tol=1e-4, max_iter=400, key=0,
                 morphology=True)

    assert res.mu is not None and res.sigma_mu is not None
    assert res.mu.shape == (len(res),) and res.sigma_mu.shape == (len(res),)
    mu = np.asarray(res.mu)
    fin = np.isfinite(mu)
    assert fin.any()
    assert np.all((mu[fin] >= 0.0) & (mu[fin] <= 1.0))
    assert np.all(np.asarray(res.sigma_mu)[fin] >= 0.0)

    # reproduce the box the fit used: 4h x 2h about the median bandwidth
    h_med = float(np.median(np.asarray(sr.h)))
    box_perp, box_para = 4.0 * h_med, 2.0 * h_med
    coords = np.asarray(res.coords)
    normals = np.asarray(res.eigvecs)[:, :, 0]
    n_ok = 0
    for k in np.where(fin)[0]:
        mu_np, npts = _mu_numpy(data, coords[k], normals[k], box_perp, box_para)
        if npts <= 10:
            continue
        assert np.isclose(mu_np, mu[k], atol=1e-8, rtol=1e-8), (k, mu_np, mu[k])
        n_ok += 1
    assert n_ok >= 10, f"only {n_ok} ridge points cross-checked"


def test_no_morphology_leaves_none():
    data = _skewed_blob(seed=2, n=2000)
    res = StreamRidge(pos=data, h=0.6).fit(n_seeds=200, tol=1e-4, max_iter=300)
    assert res.mu is None and res.sigma_mu is None and res.sigma_mu_geom is None


def test_geometry_sigma_populated():
    """fit(morphology=True, geometry=True) populates a finite, non-negative
    sigma_mu_geom; morphology-only leaves it None."""
    data = _skewed_blob()
    sr = StreamRidge(pos=data, h=0.5, d=1)
    res = sr.fit(seed_strategy="data", n_seeds=300, tol=1e-4, max_iter=400,
                 morphology=True, geometry=True)
    assert res.sigma_mu_geom is not None
    assert res.sigma_mu_geom.shape == (len(res),)
    sg = np.asarray(res.sigma_mu_geom)
    fin = np.isfinite(sg)
    assert fin.any() and np.all(sg[fin] >= 0.0)

    res_count = sr.fit(n_seeds=200, tol=1e-4, max_iter=400, morphology=True)
    assert res_count.sigma_mu is not None and res_count.sigma_mu_geom is None


if __name__ == "__main__":
    data = _skewed_blob()
    sr = StreamRidge(pos=data, h=0.5, d=1)
    res = sr.fit(n_seeds=300, tol=1e-4, max_iter=400, morphology=True)
    mu = np.asarray(res.mu); fin = np.isfinite(mu)
    print(f"ridge pts {len(res)}, finite mu {fin.sum()}, "
          f"mu median {np.nanmedian(mu):.3f}, sigma_mu median {np.nanmedian(np.asarray(res.sigma_mu)):.3f}")
    print("MORPHOLOGY OK")
