"""Tests for the legacy ``mspy.gen_ms.do_meanshift`` compat shim (compat.py).

Runnable directly (`python tests/test_compat.py`) or under pytest.
"""

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from scuds2 import LegacyRidge, StreamRidge, do_meanshift  # noqa: E402


def _stream(seed=0, n=400):
    """A wiggly 1-D stream segment with Gaussian cross-section scatter."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-8, 8, n)
    y = 0.4 * np.sin(0.6 * x) + rng.normal(0, 0.25, n)
    return x, y


def test_legacy_attrs_map_to_result():
    """rpx/rpy/seig*/leig* are exactly the documented slices of the RidgeResult."""
    x, y = _stream()
    lr = do_meanshift(x, y, scale=1.5, n_points=len(x), tol=1e-4, max_iter=300)

    assert isinstance(lr, LegacyRidge)
    coords = np.asarray(lr.result.coords)
    evals = np.asarray(lr.result.eigvals)
    evecs = np.asarray(lr.result.eigvecs)

    assert np.array_equal(lr.rpx, coords[:, 0])
    assert np.array_equal(lr.rpy, coords[:, 1])
    assert np.array_equal(lr.seigval, evals[:, 0])
    assert np.array_equal(lr.leigval, evals[:, 1])
    assert np.array_equal(lr.seigvec, evecs[:, :, 0])
    assert np.array_equal(lr.leigvec, evecs[:, :, 1])
    assert len(lr) == coords.shape[0]


def test_scale_is_inverse_bandwidth():
    """``scale`` maps to ``h = 1/scale``; seeding on all points is deterministic."""
    x, y = _stream(seed=1)
    pos = np.column_stack([x, y])

    lr = do_meanshift(x, y, scale=2.0, n_points=len(x), tol=1e-4, max_iter=300)
    direct = StreamRidge(pos=pos, h=0.5).fit(
        seed_strategy="data", n_seeds=len(x), tol=1e-4, max_iter=300)

    assert np.allclose(np.asarray(lr.result.coords), np.asarray(direct.coords),
                       atol=1e-5, rtol=1e-4)


def test_explicit_h_overrides_scale():
    x, y = _stream(seed=2)
    pos = np.column_stack([x, y])

    lr = do_meanshift(x, y, scale=0.123, h=0.5, n_points=len(x),
                      tol=1e-4, max_iter=300)
    direct = StreamRidge(pos=pos, h=0.5).fit(
        seed_strategy="data", n_seeds=len(x), tol=1e-4, max_iter=300)

    assert np.allclose(np.asarray(lr.result.coords), np.asarray(direct.coords),
                       atol=1e-5, rtol=1e-4)


def test_bound_only_requires_tub():
    x, y = _stream()
    with pytest.raises(ValueError):
        do_meanshift(x, y, bound_only=True, tub=None)


def test_bound_only_masks_unbound():
    """bound_only keeps only tub>0 rows: result matches fitting the masked data."""
    x, y = _stream(seed=3)
    rng = np.random.default_rng(99)
    tub = rng.uniform(-1, 1, len(x))           # ~half unbound (tub<=0)
    keep = tub > 0

    lr = do_meanshift(x, y, scale=1.5, n_points=int(keep.sum()),
                      bound_only=True, tub=tub, tol=1e-4, max_iter=300)
    direct = StreamRidge(
        pos=np.column_stack([x[keep], y[keep]]), h=1 / 1.5).fit(
        seed_strategy="data", n_seeds=int(keep.sum()), tol=1e-4, max_iter=300)

    assert len(lr) == int(keep.sum())
    assert np.allclose(np.asarray(lr.result.coords), np.asarray(direct.coords),
                       atol=1e-5, rtol=1e-4)


def test_do_modes_returns_modepoints():
    x, y = _stream(seed=4)
    n_seeds = 60

    lr = do_meanshift(x, y, scale=1.0, n_points=n_seeds, do_modes=True,
                      tol=1e-4, max_iter=300)
    assert lr.modepoints is not None
    assert lr.modepoints.shape == (n_seeds, 2)
    assert np.all(np.isfinite(lr.modepoints))

    lr_no = do_meanshift(x, y, scale=1.0, n_points=n_seeds, tol=1e-4, max_iter=300)
    assert lr_no.modepoints is None


def test_legacy_kernel_spatial_ignored():
    """Old helit knobs are accepted and ignored, not errors."""
    x, y = _stream(seed=5)
    lr = do_meanshift(x, y, scale=1.5, n_points=len(x), kernel="uniform",
                      spatial="kd_tree", tol=1e-4, max_iter=300)
    assert len(lr) == len(x)


if __name__ == "__main__":
    x, y = _stream()
    lr = do_meanshift(x, y, scale=1.5, n_points=len(x), do_modes=True,
                      tol=1e-4, max_iter=300)
    print(f"ridge points: {len(lr)}  modes: {lr.modepoints.shape}")
    print(f"rpx range: [{lr.rpx.min():.2f}, {lr.rpx.max():.2f}]  "
          f"seigval mean: {lr.seigval.mean():.3f}  leigval mean: {lr.leigval.mean():.3f}")
    print("COMPAT OK")
