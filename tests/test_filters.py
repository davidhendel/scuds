"""Tests for the §4.1 density cut and §4.4 ridge-quality filters.

Runnable directly (`python tests/test_filters.py`) or under pytest.
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from scuds2 import StreamRidge, filter_ridge, ridge_quality  # noqa: E402


def _two_blob_stream(seed=0, n=3000):
    """A stream segment plus a sparse low-density halo, so a density cut has
    something to remove."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-8, 8, n)
    y = 0.4 * np.sin(0.6 * x) + rng.normal(0, 0.25, n)
    stream = np.stack([x, y], 1)
    halo = rng.uniform([-12, -6], [12, 6], size=(n // 3, 2))   # diffuse background
    return np.vstack([stream, halo])


def test_seed_density_cut_reduces_and_keeps_dense():
    data = _two_blob_stream()
    sr = StreamRidge(pos=data, h=0.6, d=1)

    full = sr.fit(seed_strategy="data", n_seeds=600, tol=1e-4, max_iter=400, key=1)
    cut = sr.fit(seed_strategy="data", n_seeds=600, tol=1e-4, max_iter=400, key=1,
                 seed_density_percentile=40)

    # the cut runs SCMS on fewer seeds...
    assert len(cut) < len(full)
    # ...and the survivors are the denser ones (higher mean density than the full set)
    assert float(np.mean(cut.log_density)) >= float(np.mean(full.log_density))


def test_quality_in_unit_interval_and_filters():
    data = _two_blob_stream()
    sr = StreamRidge(pos=data, h=0.6, d=1)
    res = sr.fit(seed_strategy="data", n_seeds=600, tol=1e-4, max_iter=400)

    q = ridge_quality(res)
    assert q.shape[0] == len(res)
    assert np.all(q >= 0.0) and np.all(q <= 1.0)

    strong = filter_ridge(res, min_quality=0.5)
    assert len(strong) <= len(res)
    if len(strong) > 0:
        assert np.all(ridge_quality(strong) >= 0.5)


def test_output_density_filter():
    data = _two_blob_stream()
    sr = StreamRidge(pos=data, h=0.6, d=1)
    res = sr.fit(seed_strategy="data", n_seeds=600, tol=1e-4, max_iter=400)

    kept = filter_ridge(res, density_percentile=30)
    assert len(kept) <= len(res)
    assert float(np.min(kept.log_density)) >= np.percentile(np.asarray(res.log_density), 30) - 1e-6


if __name__ == "__main__":
    data = _two_blob_stream()
    sr = StreamRidge(pos=data, h=0.6, d=1)
    full = sr.fit(seed_strategy="data", n_seeds=600, tol=1e-4, max_iter=400, key=1)
    cut = sr.fit(seed_strategy="data", n_seeds=600, tol=1e-4, max_iter=400, key=1,
                 seed_density_percentile=40)
    q = ridge_quality(full)
    strong = filter_ridge(full, min_quality=0.5)
    dens = filter_ridge(full, density_percentile=30)
    print(f"seeds full->cut: {len(full)} -> {len(cut)}  "
          f"(mean logp {np.mean(full.log_density):.3f} -> {np.mean(cut.log_density):.3f})")
    print(f"quality q: min {q.min():.3f} max {q.max():.3f} mean {q.mean():.3f}")
    print(f"min_quality=0.5 keeps {len(strong)}/{len(full)}; "
          f"density_pct=30 keeps {len(dens)}/{len(full)}")
    print("FILTERS OK")
