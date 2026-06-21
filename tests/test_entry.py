"""Entry points: from_image (pixels → weighted points) and grid="auto" behaviour."""
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)

from scuds2 import StreamRidge


def _image_with_ridge(ny=60, nx=120):
    """A sinusoidal ridge baked into a 2-D image (intensity = local density)."""
    img = np.zeros((ny, nx))
    xs = np.arange(nx)
    yc = ny / 2 + 0.25 * ny * np.sin(2 * np.pi * xs / nx)
    yy = np.arange(ny)[:, None]
    img = np.exp(-0.5 * ((yy - yc[None, :]) / 3.0) ** 2)
    return img


def test_from_image_runs_and_finds_ridge():
    img = _image_with_ridge()
    sr = StreamRidge.from_image(img, cell=1.0, h=4.0, d=1)
    assert sr.grid_cell is None                 # pixels are already the reduced rep
    assert sr.pos.shape[0] == int((img > 0.0).sum())
    res = sr.fit(seed_strategy="data", n_seeds=250, tol=1e-4, max_iter=400)
    assert int(np.asarray(res.converged).sum()) > 60


def test_grid_auto_thresholds():
    rng = np.random.default_rng(0)
    small = rng.uniform(-5, 5, (4000, 2))
    big = rng.uniform(-5, 5, (60000, 2))
    # auto: below grid_min_n stays raw, above bins to super-particles
    assert StreamRidge(pos=small, h=0.5).grid_cell is None
    sr_big = StreamRidge(pos=big, h=0.5, grid_min_n=50000)
    assert sr_big.grid_cell is not None
    assert sr_big.pos.shape[0] < sr_big.n_full
    # None forces raw even for large N
    assert StreamRidge(pos=big, h=0.5, grid_cell=None).grid_cell is None


def test_full_data_retained_under_grid():
    rng = np.random.default_rng(1)
    data = rng.uniform(-5, 5, (9000, 2))
    sr = StreamRidge(pos=data, h=0.5, grid_cell=0.5 / 3)
    assert sr.pos.shape[0] < sr.n_full
    assert sr.full_pos.shape[0] == sr.n_full == data.shape[0]
