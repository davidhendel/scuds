"""End-to-end test: run scuds2 SCMS on a real scfgpu snapshot at scale.

Exercises the full path — adapter -> bandwidth -> chunked GPU fit -> output —
on the unbound tidal debris (the actual stream) of a late snapshot, where the
1-D ridge is well defined. ~1e5 candidate points, subsampled and seed-chunked
so a 1e6-particle snap fits in GPU memory.

Sanity (not bit-exact): high convergence fraction, ridge points sit on the
density crest (higher log-density than their seeds), and the ridge is thinner
(more elongated) than the raw data cross-section.

Runnable directly (`python tests/test_snaps.py`) or under pytest. Skips
cleanly if no snapshot is found.
"""

import glob
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

import jax.numpy as jnp  # noqa: E402
from scuds2 import StreamRidge  # noqa: E402
from scuds2.kde import kde_terms  # noqa: E402

SNAP_GLOB = "/home/david/hobby/scfgpu/runs/run_20260507_145549/snaps/snap_0012000.npz"


def _find_snap():
    hits = glob.glob(SNAP_GLOB)
    return hits[0] if hits else None


def _elongation(a):
    """minor/major PCA eigenvalue ratio (small = elongated/1-D)."""
    a = np.asarray(a) - np.asarray(a).mean(0)
    ev = np.linalg.eigvalsh(np.cov(a.T))
    return float(ev.min() / ev.max())


def run_e2e(snap, n_data=50000, n_seeds=1500, seed_batch=256, seed=0):
    d = np.load(snap)
    unbound = ~d["bound"].astype(bool)
    xy = d["pos"][:, :2][unbound]
    mass = d["mass"][unbound]

    rng = np.random.default_rng(seed)
    idx = rng.choice(xy.shape[0], size=min(n_data, xy.shape[0]), replace=False)
    data, mass = xy[idx], mass[idx]

    sr = StreamRidge(pos=data, mass=mass, d=1)
    seed_idx = rng.choice(data.shape[0], size=min(n_seeds, data.shape[0]), replace=False)
    seeds = data[seed_idx]

    t0 = time.time()
    res = sr.fit(seeds=seeds, tol=1e-4, max_iter=500, seed_batch=seed_batch)
    res.coords.block_until_ready()
    dt = time.time() - t0

    # density at the seeds (pre-SCMS) for the "moved uphill" crest check
    seed_lp = np.array([
        float(kde_terms(jnp.asarray(s), sr.pos, sr.mass, sr.h, sr.f_h)[0])
        for s in seeds[:300]
    ])
    info = {
        "n_data": data.shape[0],
        "n_seeds": seeds.shape[0],
        "h": float(sr.h[0]),
        "conv_frac": float(np.asarray(res.converged).mean()),
        "ridge_logp_mean": float(np.asarray(res.log_density).mean()),
        "seed_logp_mean": float(seed_lp.mean()),
        "ridge_elong": _elongation(res.coords),
        "data_elong": _elongation(data),
        "secs": dt,
    }
    return res, data, info


def test_e2e_snap():
    snap = _find_snap()
    if snap is None:
        import pytest
        pytest.skip("no scfgpu snapshot available")
    _, _, info = run_e2e(snap)
    assert info["conv_frac"] > 0.8, info
    # ridge sits on the density crest: higher density than the seeds it came from
    assert info["ridge_logp_mean"] >= info["seed_logp_mean"], info
    # ridge is thinner than the data cross-section
    assert info["ridge_elong"] <= info["data_elong"], info


if __name__ == "__main__":
    snap = _find_snap()
    if snap is None:
        print("SKIP: no snapshot found at", SNAP_GLOB)
        sys.exit(0)
    print("snap:", os.path.basename(snap))
    _, _, info = run_e2e(snap)
    for k, v in info.items():
        print(f"  {k:18s} {v}")
    ok = (info["conv_frac"] > 0.8 and
          info["ridge_logp_mean"] >= info["seed_logp_mean"] and
          info["ridge_elong"] <= info["data_elong"])
    print("E2E OK" if ok else "E2E FAIL")
