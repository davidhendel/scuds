"""Spatial-index lab: dense-fused vs neighbor-gather KDE step.

Compares the package's dense elementwise kernel (visits all N, fully fused) against
a fixed-radius neighbor GATHER (visits ~rho neighbours via a precomputed cKDTree
ball query, padded to K). The gather is the *best case* for the spatial index — no
grid bookkeeping, perfect neighbour lists — so it's an upper bound on what a GPU
cell-list (PLAN.md 4.9) could achieve. Question: does cutting FLOPs O(N)->O(rho)
beat dense on THIS GPU, given dense never materialises anything and gather must
materialise/scatter-read the neighbour block?

Reports: rho distribution, cKDTree build+query cost (host; recurring for moving
queries), kernel compile/run time, peak GPU memory, and dense-vs-gather parity.

GPU:  LD_LIBRARY_PATH=/usr/lib/wsl/lib XLA_PYTHON_CLIENT_PREALLOCATE=false \
      python3 scripts/spatial_kde_lab.py --n-data 200000 --n-seeds 2000
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import sim_sources as S                                          # noqa: E402
from scuds2.kde import _kde_terms_gaussian_d2 as kde_dense       # noqa: E402


def kde_gather(x, idx, data, w, h, total_w, f_h):
    """Same math as kde_dense but over the gathered neighbour set idx (-1 = pad)."""
    valid = idx >= 0
    nbr = data[idx]                                   # (K, 2) gather
    wv = w[idx]
    dx = x[0] - nbr[:, 0]
    dy = x[1] - nbr[:, 1]
    inv_h2 = 1.0 / (h * h)
    sq = (dx * dx + dy * dy) * inv_h2
    k = jnp.where(valid & (sq <= f_h * f_h), wv * (h ** -2) * jnp.exp(-0.5 * sq), 0.0)
    Ssum = jnp.sum(k)
    k_h2 = k * inv_h2
    gnx = jnp.sum(k_h2 * (-dx)); gny = jnp.sum(k_h2 * (-dy))
    denom = jnp.sum(k_h2)
    gx, gy = gnx / Ssum, gny / Ssum
    k_h4 = k * inv_h2 * inv_h2
    H00 = jnp.sum(k_h4 * dx * dx); H01 = jnp.sum(k_h4 * dx * dy); H11 = jnp.sum(k_h4 * dy * dy)
    h00 = H00 / Ssum - denom / Ssum - gx * gx
    h01 = H01 / Ssum - gx * gy
    h11 = H11 / Ssum - denom / Ssum - gy * gy
    log_p = jnp.log(Ssum) - jnp.log(total_w) - math.log(2.0 * math.pi)
    return log_p, jnp.array([gx, gy]), jnp.array([[h00, h01], [h01, h11]]), jnp.array([gnx / denom, gny / denom])


def build_neighbors(tree, seeds, r, cap):
    """Padded (M,K) neighbour-index array via ball query. Returns idx(-1 pad), counts, K, overflow."""
    t0 = time.perf_counter()
    lists = tree.query_ball_point(seeds, r, workers=-1)
    t_query = time.perf_counter() - t0
    counts = np.fromiter((len(l) for l in lists), int, len(lists))
    K = int(min(cap, counts.max()))
    idx = np.full((len(seeds), K), -1, np.int32)
    overflow = 0
    for i, l in enumerate(lists):
        l = np.asarray(l, np.int32)
        if l.size > K:
            overflow += 1; l = l[:K]
        idx[i, :l.size] = l
    return idx, counts, K, overflow, t_query


def build_grid(data_np, w_np, cell):
    """Bin particles to occupied grid cells -> (centroid, summed-mass) super-particles.
    Mass-weighted centroid preserves the first moment; one-time host preprocess."""
    t0 = time.perf_counter()
    ij = np.floor((data_np - data_np.min(0)) / cell).astype(np.int64)
    cells, inv = np.unique(ij, axis=0, return_inverse=True)
    M = len(cells)
    wsum = np.zeros(M); np.add.at(wsum, inv, w_np)
    cx = np.zeros(M); np.add.at(cx, inv, data_np[:, 0] * w_np)
    cy = np.zeros(M); np.add.at(cy, inv, data_np[:, 1] * w_np)
    centers = np.stack([cx / wsum, cy / wsum], 1).astype(np.float32)
    return centers, wsum.astype(np.float32), time.perf_counter() - t0


def _normals(hess):
    """Normal (smallest-eigenvalue) eigenvector of each (2,2) Hessian."""
    _, evec = np.linalg.eigh(np.asarray(hess))
    return evec[:, :, 0]


def _angle_deg(n1, n2):
    """Sign-invariant angle (deg) between unit normals."""
    dot = np.clip(np.abs(np.sum(n1 * n2, axis=1)), 0.0, 1.0)
    return np.degrees(np.arccos(dot))


def timed(fn, n=4):
    jax.block_until_ready(fn())
    t0 = time.perf_counter()
    for _ in range(n):
        jax.block_until_ready(fn())
    return (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-data", type=int, default=200_000)
    ap.add_argument("--n-seeds", type=int, default=2000)
    ap.add_argument("--h", type=float, default=11.0)
    ap.add_argument("--f-h", type=float, default=5.0)
    ap.add_argument("--cap", type=int, default=60000, help="max neighbours per seed (K)")
    ap.add_argument("--scan", action="store_true", help="scan N: dense full-data vs gridded super-particles")
    ap.add_argument("--scan-cell", action="store_true", help="scan grid cell size at full N (accuracy/speed front)")
    ap.add_argument("--cell-frac", type=float, default=1/3, help="grid cell size as a fraction of h")
    args = ap.parse_args()
    print(f"backend {jax.default_backend()}  h={args.h}  f_h={args.f_h}  cap={args.cap}")

    pos, mass, _ = S.load_debris(None)
    P = np.ascontiguousarray(pos[:, :2]).astype(np.float32)
    rng = np.random.default_rng(0)

    if args.scan:
        cell = args.cell_frac * args.h
        seeds_np = P[rng.choice(P.shape[0], args.n_seeds, replace=False)]
        seeds = jnp.asarray(seeds_np)
        print(f"N-scan: dense(full) vs grid(cell={cell:.2f}={args.cell_frac:.2f}h)  M_seeds={args.n_seeds}")
        print(f"{'N':>9} {'M_cells':>8} {'bin(s)':>7} {'dense_ms':>9} {'grid_ms':>8} {'speedup':>8} {'normal_err_deg(med/p95)':>24}")
        for N in (50_000, 100_000, 200_000, 400_000, P.shape[0]):
            si = rng.choice(P.shape[0], min(N, P.shape[0]), replace=False)
            d_np, wd_np = P[si], mass[si].astype(np.float32)
            data = jnp.asarray(d_np); w = jnp.asarray(wd_np); h = jnp.full(si.size, args.h, jnp.float32)
            gc, gw, t_bin = build_grid(d_np, wd_np, cell)
            gcj = jnp.asarray(gc); gwj = jnp.asarray(gw); gh = jnp.full(gc.shape[0], args.h, jnp.float32)
            f_full = jax.jit(jax.vmap(lambda x: kde_dense(x, data, w, h, args.f_h)))
            f_grid = jax.jit(jax.vmap(lambda x: kde_dense(x, gcj, gwj, gh, args.f_h)))
            a = jax.block_until_ready(f_full(seeds)); b = jax.block_until_ready(f_grid(seeds))
            ang = _angle_deg(_normals(a[2]), _normals(b[2]))
            t_full = timed(lambda: f_full(seeds)); t_grid = timed(lambda: f_grid(seeds))
            print(f"{si.size:>9} {gc.shape[0]:>8} {t_bin:>7.2f} {t_full*1e3:>9.2f} {t_grid*1e3:>8.2f} "
                  f"{t_full/t_grid:>7.2f}x {np.median(ang):>10.2f} /{np.percentile(ang,95):>7.2f}")
        print("DONE")
        return

    if args.scan_cell:
        d_np, wd_np = P, mass.astype(np.float32)
        data = jnp.asarray(d_np); w = jnp.asarray(wd_np); h = jnp.full(P.shape[0], args.h, jnp.float32)
        seeds = jnp.asarray(P[rng.choice(P.shape[0], args.n_seeds, replace=False)])
        f_full = jax.jit(jax.vmap(lambda x: kde_dense(x, data, w, h, args.f_h)))
        a = jax.block_until_ready(f_full(seeds)); n_ref = _normals(a[2]); lp_ref = np.asarray(a[0])
        t_full = timed(lambda: f_full(seeds))
        print(f"cell-size scan at full N={P.shape[0]}  (dense ref {t_full*1e3:.2f} ms)  M_seeds={args.n_seeds}")
        print(f"{'cell/h':>7} {'cell':>6} {'M_cells':>8} {'bin(s)':>7} {'grid_ms':>8} {'speedup':>8} "
              f"{'normal_err(med/p95)':>22} {'logp_relerr_med':>15}")
        for frac in (0.2, 0.333, 0.5, 0.75, 1.0, 1.5):
            cell = frac * args.h
            gc, gw, t_bin = build_grid(d_np, wd_np, cell)
            gcj = jnp.asarray(gc); gwj = jnp.asarray(gw); gh = jnp.full(gc.shape[0], args.h, jnp.float32)
            f_grid = jax.jit(jax.vmap(lambda x: kde_dense(x, gcj, gwj, gh, args.f_h)))
            b = jax.block_until_ready(f_grid(seeds))
            ang = _angle_deg(n_ref, _normals(b[2]))
            lp_rel = np.abs(np.asarray(b[0]) - lp_ref) / (np.abs(lp_ref) + 1e-9)
            t_grid = timed(lambda: f_grid(seeds))
            print(f"{frac:>7.2f} {cell:>6.2f} {gc.shape[0]:>8} {t_bin:>7.2f} {t_grid*1e3:>8.2f} "
                  f"{t_full/t_grid:>7.2f}x {np.median(ang):>9.3f} /{np.percentile(ang,95):>7.3f} "
                  f"{np.median(lp_rel):>15.2e}")
        print("DONE")
        return
    N = min(args.n_data, P.shape[0])
    si = rng.choice(P.shape[0], N, replace=False)
    data_np, w_np = P[si], mass[si].astype(np.float32)
    seeds_np = data_np[rng.choice(N, args.n_seeds, replace=False)]
    data = jnp.asarray(data_np); w = jnp.asarray(w_np)
    seeds = jnp.asarray(seeds_np); h = jnp.full(N, args.h, jnp.float32)
    total_w = jnp.sum(w)
    print(f"N={N}  M={args.n_seeds}")

    # --- spatial structure ---
    t0 = time.perf_counter(); tree = cKDTree(data_np); t_build = time.perf_counter() - t0
    idx_np, counts, K, overflow, t_query = build_neighbors(tree, seeds_np, args.f_h * args.h, args.cap)
    print(f"rho (neighbours within f_h*h={args.f_h*args.h:.0f}): mean {counts.mean():.0f}  "
          f"median {np.median(counts):.0f}  p99 {np.percentile(counts,99):.0f}  max {counts.max()}")
    print(f"  N/rho_mean = {N/max(counts.mean(),1):.1f}x potential FLOP cut;  K(pad)={K}  "
          f"overflow seeds={overflow}")
    print(f"  cKDTree build {t_build:.2f}s + ball-query {t_query:.2f}s (host; RECURS per-iter for moving queries)")
    idx = jnp.asarray(idx_np)

    # --- kernels ---
    f_dense = jax.jit(jax.vmap(lambda x: kde_dense(x, data, w, h, args.f_h)))
    f_gather = jax.jit(jax.vmap(lambda x, ix: kde_gather(x, ix, data, w, args.h, total_w, args.f_h)))

    # parity
    a = jax.block_until_ready(f_dense(seeds))
    b = jax.block_until_ready(f_gather(seeds, idx))
    print("parity (dense vs gather):")
    for nm, ai, bi in zip(("log_p", "g", "hess", "ms"), a, b):
        d = float(np.max(np.abs(np.asarray(ai) - np.asarray(bi))))
        print(f"  {nm:6}: max|Δ|={d:.2e}")

    # timing + memory
    t_d = timed(lambda: f_dense(seeds))
    mem_d = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1e9
    t_g = timed(lambda: f_gather(seeds, idx))
    mem_g = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1e9
    print(f"dense  step: {t_d*1e3:8.2f} ms   peak GPU {mem_d:.2f} GB")
    print(f"gather step: {t_g*1e3:8.2f} ms   peak GPU {mem_g:.2f} GB   "
          f"({t_d/t_g:.2f}x vs dense, gather query NOT counted)")
    print("DONE")


if __name__ == "__main__":
    main()
