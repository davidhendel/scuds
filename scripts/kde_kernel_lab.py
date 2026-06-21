"""Kernel lab: elementwise vs einsum Gaussian KDE terms.

Mirrors scfgpu's analysis/benchmarks method. The current package kernel
(`_kde_terms_gaussian`) builds the Hessian with `einsum("n,ni,nj->ij")` +
`outer` + `eye`, which vmapped over M seeds materialises an (M,N,D) intermediate
(the reason `seed_batch` exists). The elementwise D=2 form below replaces that
with fused (N,)-reductions (zero einsum/dot_general), the scfgpu "blockred"
pattern. This script (a) checks the two produce identical (log_p,g,hess,ms) and
(b) compares per-call time and peak GPU memory, vmapped over seeds.

GPU:  LD_LIBRARY_PATH=/usr/lib/wsl/lib python3 scripts/kde_kernel_lab.py --kernel ew
      (run once per --kernel {ein,ew} for clean per-process peak memory)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import sim_sources as S                                    # noqa: E402
from scuds2.kde import _kde_terms_gaussian as kde_einsum   # current einsum form  # noqa: E402


def kde_ew(x, data, w, h, f_h):
    """Elementwise D=2 Gaussian KDE terms — same math as `_kde_terms_gaussian`,
    no einsum/outer/eye. Returns (log_p, g, hess, ms)."""
    dx = x[0] - data[:, 0]
    dy = x[1] - data[:, 1]
    inv_h2 = 1.0 / (h * h)                       # (N,) = 1/h^2 = h^-D for D=2
    sq = (dx * dx + dy * dy) * inv_h2            # ||(x-x_i)/h||^2
    k = w * (h ** (-2)) * jnp.exp(-0.5 * sq)
    k = jnp.where(sq <= f_h * f_h, k, 0.0)
    Ssum = jnp.sum(k)

    k_h2 = k * inv_h2
    gnx = jnp.sum(k_h2 * (-dx))                  # g_num = sum(k_h2 * (x_i - x))
    gny = jnp.sum(k_h2 * (-dy))
    denom = jnp.sum(k_h2)
    gx, gy = gnx / Ssum, gny / Ssum
    msx, msy = gnx / denom, gny / denom

    k_h4 = k * inv_h2 * inv_h2
    H00 = jnp.sum(k_h4 * dx * dx)
    H01 = jnp.sum(k_h4 * dx * dy)
    H11 = jnp.sum(k_h4 * dy * dy)
    h00 = H00 / Ssum - denom / Ssum - gx * gx
    h01 = H01 / Ssum - gx * gy
    h11 = H11 / Ssum - denom / Ssum - gy * gy

    log_p = jnp.log(Ssum) - jnp.log(jnp.sum(w)) - math.log(2.0 * math.pi)  # 0.5*D*log(2pi), D=2
    g = jnp.array([gx, gy])
    hess = jnp.array([[h00, h01], [h01, h11]])
    ms = jnp.array([msx, msy])
    return log_p, g, hess, ms


def _load(n, seed=0):
    pos, mass, _ = S.load_debris(None)
    P = np.ascontiguousarray(pos[:, :2])
    rng = np.random.default_rng(seed)
    n = min(n, P.shape[0])
    idx = rng.choice(P.shape[0], n, replace=False)
    dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    data = jnp.asarray(P[idx], dt); w = jnp.asarray(mass[idx], dt)
    h = jnp.full(n, 11.0, dt)
    return data, w, h, rng


def parity(n=5000, m=64):
    data, w, h, rng = _load(n, seed=0)
    seeds = data[rng.choice(n, m, replace=False)]
    a = jax.vmap(lambda x: kde_einsum(x, data, w, h, 5.0))(seeds)
    b = jax.vmap(lambda x: kde_ew(x, data, w, h, 5.0))(seeds)
    print(f"parity ({data.dtype}, vmap over {m} seeds, N={n}):")
    for nm, ai, bi in zip(("log_p", "g", "hess", "ms"), a, b):
        ai, bi = np.asarray(ai), np.asarray(bi)
        d = float(np.max(np.abs(ai - bi)))
        rel = d / (float(np.max(np.abs(ai))) + 1e-30)
        print(f"  {nm:6}: max|Δ|={d:.2e}  rel={rel:.2e}")


def bench(kernel, n, m, n_run=6):
    data, w, h, rng = _load(n, seed=1)
    seeds = data[rng.choice(n, m, replace=False)]
    fn = kde_einsum if kernel == "ein" else kde_ew
    step = jax.jit(jax.vmap(lambda x: fn(x, data, w, h, 5.0)))
    try:
        t0 = time.perf_counter(); jax.block_until_ready(step(seeds))
        t_comp = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(n_run):
            jax.block_until_ready(step(seeds))
        dt = (time.perf_counter() - t0) / n_run
        peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1e9
        print(f"  kernel={kernel:3}  N={n:>8} M={m}: {dt*1e3:8.2f} ms/call  "
              f"(compile {t_comp:.2f}s)  peak GPU {peak:.2f} GB")
    except Exception as e:
        print(f"  kernel={kernel:3}  N={n:>8} M={m}: FAILED — {type(e).__name__}: {str(e)[:80]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", choices=["ein", "ew"], default="ew")
    ap.add_argument("--n-data", type=int, default=200_000)
    ap.add_argument("--n-seeds", type=int, default=2000)
    ap.add_argument("--big", action="store_true", help="also bench N=1e6 (einsum likely OOMs)")
    ap.add_argument("--x64", action="store_true", help="rigorous float64 parity check")
    args = ap.parse_args()
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    print(f"backend: {jax.default_backend()}  x64: {jax.config.jax_enable_x64}")
    parity()
    print(f"\nbench (f32, vmap over seeds):")
    bench(args.kernel, args.n_data, args.n_seeds)
    if args.big:
        bench(args.kernel, 1_000_000, args.n_seeds)
    print("done")


if __name__ == "__main__":
    main()
