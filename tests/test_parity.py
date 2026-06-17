"""Parity test: scuds2 JAX SCMS vs the EuDirSCMS numpy reference.

THE ACCEPTANCE GATE for Phase 1. Both run on the same synthetic data with the
same fixed bandwidth and the f_h mask disabled (f_h=inf), so they should reach
the same ridge fixed points. We assert agreement to a tight tolerance.

Runnable directly (`python tests/test_parity.py`) or under pytest.
"""

import os
import sys

import jax
import pytest

jax.config.update("jax_enable_x64", True)  # match the numpy reference's float64

import numpy as np
import jax.numpy as jnp

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))


def _find_eudirscms():
    """Locate the EuDirSCMS reference (zhangyk8/EuDirSCMS).

    It's a third-party repo (no redistributable license), so it lives OUTSIDE
    this tree rather than being vendored or committed. Set EUDIRSCMS_PATH to its
    checkout (the repo root, or the WeightedDirSCMS dir directly); we also probe
    the default ~/hobby/refs/EuDirSCMS. Returns the dir holding the *weighted*
    SCMS_fun.py (needed for the wt= kwarg), or None if not installed.

    We probe the WeightedDirSCMS subdir before the bare root: EuDirSCMS ships an
    unweighted SCMS_fun.py at its root and the weighted one under
    WeightedDirSCMS/, and the parity test needs the weighted variant.
    """
    roots = []
    env = os.environ.get("EUDIRSCMS_PATH")
    if env:
        roots += [os.path.join(env, "WeightedDirSCMS"), env]
    default = os.path.expanduser("~/hobby/refs/EuDirSCMS")
    roots += [os.path.join(default, "WeightedDirSCMS"), default]
    for r in roots:
        if os.path.isfile(os.path.join(r, "SCMS_fun.py")):
            return r
    return None


_REF_DIR = _find_eudirscms()
if _REF_DIR is not None:
    sys.path.insert(0, _REF_DIR)
    import SCMS_fun  # noqa: E402  (the reference)
else:
    SCMS_fun = None

from scuds2 import StreamRidge  # noqa: E402

needs_ref = pytest.mark.skipif(
    SCMS_fun is None,
    reason="EuDirSCMS reference not found; set EUDIRSCMS_PATH "
           "(or place it at ~/hobby/refs/EuDirSCMS) to run parity.",
)


def _make_data(seed=0, n=300):
    """Noisy 1-D ridge embedded in 2-D: (s, sin(s)) + Gaussian noise."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.0, 2.0 * np.pi, size=n)
    xy = np.stack([s, np.sin(s)], axis=1)
    xy = xy + rng.normal(scale=0.10, size=xy.shape)
    return xy.astype(np.float64)


def run_parity(seed=0, n=300, n_seeds=40, h=0.3, weighted=False):
    data = _make_data(seed, n)
    rng = np.random.default_rng(seed + 1)
    seed_idx = rng.choice(n, size=n_seeds, replace=False)
    seeds = data[seed_idx].copy()
    wt = rng.uniform(0.5, 2.0, size=n) if weighted else None

    # Reference: absolute proj-grad criterion, run hard to convergence.
    ref_path = SCMS_fun.SCMS_Log_KDE(
        seeds.copy(), data, d=1, h=h, eps=1e-9, max_iter=3000, wt=wt,
        stop_cri="proj_grad",
    )
    ref_final = np.asarray(ref_path[:, :, -1])

    # scuds2: mask disabled (f_h=inf) for an exact match; tight tol.
    mass = wt if wt is not None else None
    sr = StreamRidge(pos=data, mass=mass, h=h, f_h=np.inf, d=1)
    res = sr.fit(seeds=seeds, tol=1e-9, max_iter=3000, converge_frac=100.0)
    jax_final = np.asarray(res.coords)

    diff = np.linalg.norm(ref_final - jax_final, axis=1)
    return diff, ref_final, jax_final


@needs_ref
def test_parity_unweighted():
    diff, _, _ = run_parity(weighted=False)
    assert diff.max() < 1e-4, f"max ridge-point disagreement {diff.max():.3e}"


@needs_ref
def test_parity_weighted():
    diff, _, _ = run_parity(weighted=True)
    assert diff.max() < 1e-4, f"max ridge-point disagreement {diff.max():.3e}"


if __name__ == "__main__":
    if SCMS_fun is None:
        sys.exit("EuDirSCMS reference not found; set EUDIRSCMS_PATH "
                 "(or place it at ~/hobby/refs/EuDirSCMS) to run parity.")
    for wname, w in [("unweighted", False), ("weighted", True)]:
        diff, ref, jx = run_parity(weighted=w)
        print(f"[{wname}] seeds={len(diff)}  "
              f"max|Δ|={diff.max():.3e}  mean|Δ|={diff.mean():.3e}  "
              f"median|Δ|={np.median(diff):.3e}")
    print("PARITY OK" if diff.max() < 1e-4 else "PARITY FAIL")
