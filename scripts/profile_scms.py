"""Profile where a StreamRidge.fit spends time.

Separates JIT-compile from run, breaks the fit into phases (SCMS loop / diagnostics
/ morphology / geometry), counts how many while-loop iterations convergence takes,
and isolates the KDE reduction from the eigendecomposition+projection. A short
example runs in a few seconds on the GPU.

GPU:  LD_LIBRARY_PATH=/usr/lib/wsl/lib python3 scripts/profile_scms.py
      (through the tool this also needs dangerouslyDisableSandbox -- see the
       gpu-sandbox-access memory)
Options: --n-data --n-seeds --h --max-iter --morphology --geometry
         --trace LOGDIR   (dump a Perfetto/TensorBoard op-level trace)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import sim_sources as S                                       # noqa: E402
from scuds2 import StreamRidge                                # noqa: E402
from scuds2.kde import kde_terms                              # noqa: E402
from scuds2.scms import _seed_diagnostics, _seed_step         # noqa: E402


def _block(x):
    """block_until_ready over arrays / RidgeResult / tuples."""
    if hasattr(x, "coords"):                                  # RidgeResult
        x = [a for a in (x.coords, x.eigvals, x.eigvecs, x.log_density,
                         x.proj_grad, x.converged, x.mu, x.sigma_mu,
                         x.sigma_mu_geom) if a is not None]
    return jax.block_until_ready(x)


def time_compile_run(make_call, n_run=3):
    """Return (compile+first-run seconds, steady-state run seconds)."""
    t0 = time.perf_counter(); _block(make_call()); t_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n_run):
        _block(make_call())
    t_run = (time.perf_counter() - t0) / n_run
    return t_first, t_run


@partial(jax.jit, static_argnums=(6, 7, 9, 10))
def _fit_loop_counted(seeds, data, w, h, f_h, tol, d, max_iter, converge_frac, kernel, hessian):
    """Same as scms._fit_loop but returns the iteration count."""
    step = jax.vmap(lambda x: _seed_step(x, data, w, h, f_h, d, kernel, hessian))
    frac = converge_frac / 100.0

    def cond(c):
        _, conv, it = c
        return (it < max_iter) & (jnp.mean(conv) < frac)

    def body(c):
        X, conv, it = c
        Xn, err = step(X)
        return jnp.where(conv[:, None], X, Xn), conv | (err < tol), it + 1

    return jax.lax.while_loop(cond, body, (seeds, jnp.zeros(seeds.shape[0], bool), 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-data", type=int, default=100_000)
    ap.add_argument("--n-seeds", type=int, default=2000)
    ap.add_argument("--h", type=float, default=11.0)
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--morphology", action="store_true")
    ap.add_argument("--geometry", action="store_true")
    ap.add_argument("--trace", default=None, help="logdir for a jax.profiler op-level trace")
    args = ap.parse_args()

    print(f"backend: {jax.default_backend()}  devices: {jax.devices()}  x64: {jax.config.jax_enable_x64}")
    pos, mass, fname = S.load_debris(None)
    P = np.ascontiguousarray(pos[:, :2])
    rng = np.random.default_rng(0)
    si = rng.choice(P.shape[0], min(args.n_data, P.shape[0]), replace=False)
    sr = StreamRidge(pos=P[si], mass=mass[si], h=args.h, d=1)
    sd = rng.choice(si.size, args.n_seeds, replace=False)
    seeds = np.asarray(sr.pos)[sd]
    data, w, h, f_h, d, kern, hess = sr.pos, sr.mass, sr.h, sr.f_h, sr.d, sr.kernel, sr.hessian
    tol, citer = 1e-4, 99.0
    print(f"snap={fname}  N_data={si.size}  N_seeds={args.n_seeds}  h={args.h}  "
          f"max_iter={args.max_iter}")
    print(f"morphology={args.morphology}  geometry={args.geometry}\n")

    # ---- 1. end-to-end fit (single pass; batching is gone) ----
    def do_fit():
        return sr.fit(seeds=seeds, tol=tol, max_iter=args.max_iter,
                      morphology=args.morphology, geometry=args.geometry)
    t_first, t_run = time_compile_run(do_fit, n_run=2)
    res = do_fit()
    conv = int(np.asarray(res.converged).sum())
    print("== end-to-end fit ==")
    print(f"  compile+run : {t_first:7.3f}s")
    print(f"  run-only    : {t_run:7.3f}s   ({conv}/{args.n_seeds} converged)")
    print(f"  -> compile overhead ~{t_first - t_run:.3f}s\n")

    # ---- 2. phase breakdown (single batch = all seeds, no chunking) ----
    js = jnp.asarray(seeds)
    loop_call = lambda: _fit_loop_counted(js, data, w, h, f_h, tol, d, args.max_iter, citer, kern, hess)
    t_loop_c, t_loop = time_compile_run(loop_call, n_run=3)
    X, cvec, n_it = loop_call(); _block((X, cvec, n_it)); n_it = int(n_it)
    coords = X

    step_fn = jax.jit(jax.vmap(lambda x: _seed_step(x, data, w, h, f_h, d, kern, hess)))
    _, t_step = time_compile_run(lambda: step_fn(coords), n_run=5)

    kde_fn = jax.jit(jax.vmap(lambda x: kde_terms(x, data, w, h, f_h, kern)))
    _, t_kde = time_compile_run(lambda: kde_fn(coords), n_run=5)

    diag_fn = jax.jit(jax.vmap(lambda x: _seed_diagnostics(x, data, w, h, f_h, kern, hess)))
    _, t_diag = time_compile_run(lambda: diag_fn(coords), n_run=5)

    print(f"== phase breakdown (all {args.n_seeds} seeds, one batch) ==")
    print(f"  SCMS loop run-only : {t_loop:7.3f}s   ({n_it} iterations, {int(cvec.sum())}/{args.n_seeds} conv)")
    print(f"     per iteration    : {t_loop / max(n_it,1)*1e3:7.2f}ms")
    print(f"  one vmapped step    : {t_step*1e3:7.2f}ms   (kde+eigh+project, x{n_it} ~= {t_step*n_it:.3f}s)")
    print(f"     of which kde only : {t_kde*1e3:7.2f}ms   ({100*t_kde/max(t_step,1e-9):.0f}% of a step)")
    print(f"     eigh+project rest : {(t_step-t_kde)*1e3:7.2f}ms   ({100*(t_step-t_kde)/max(t_step,1e-9):.0f}% of a step)")
    print(f"  diagnostics pass     : {t_diag*1e3:7.2f}ms   (full KDE+eigh again at converged pts)")
    if args.morphology:
        from scuds2.morphology import mu_sigma_box
        normals = jnp.asarray(np.asarray(res.eigvecs)[:, :, 0])
        bp, bpa = 4.0 * args.h, 2.0 * args.h
        morph_fn = jax.jit(jax.vmap(lambda x, ax: mu_sigma_box(x, ax, data, bp, bpa, 5)))
        _, t_morph = time_compile_run(lambda: morph_fn(coords, normals), n_run=5)
        print(f"  morphology (mu+sig)  : {t_morph*1e3:7.2f}ms   (dense O(M*N) box)")
    print()

    # ---- 3. per-step scaling in N_data (is it KDE-reduction bound?) ----
    print("== per-step cost vs N_data (one batch of seeds) ==")
    for nd in (25_000, 50_000, 100_000, min(400_000, P.shape[0])):
        s2 = rng.choice(P.shape[0], min(nd, P.shape[0]), replace=False)
        sr2 = StreamRidge(pos=P[s2], mass=mass[s2], h=args.h, d=1)
        f2 = jax.jit(jax.vmap(lambda x: _seed_step(x, sr2.pos, sr2.mass, sr2.h, sr2.f_h, d, kern, hess)))
        _, ts = time_compile_run(lambda: f2(coords), n_run=4)
        print(f"  N={s2.size:>7}: {ts*1e3:7.2f}ms/step   ({ts*1e6/s2.size:.3f} us per 1k data... )" )
    print()

    # ---- 4. optional op-level trace ----
    if args.trace:
        os.makedirs(args.trace, exist_ok=True)
        with jax.profiler.trace(args.trace):
            _block(do_fit())
        print(f"op-level trace written to {args.trace}  "
              f"(open with: tensorboard --logdir {args.trace}, or load the .pb in Perfetto)")
    print("done")


if __name__ == "__main__":
    main()
