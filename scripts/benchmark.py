"""Benchmark scuds2 (JAX) vs the EuDirSCMS numpy reference.

Same algorithm (we ported SCMS_Log_KDE), so this is an apples-to-apples speed
test. Fairness controls:
  * identical data, seeds, bandwidth, f_h=inf (no mask, exact match);
  * a FIXED iteration count with early-stopping disabled, so both do the same
    work per run (per-iteration throughput, not who-converges-first);
  * JAX timed warm (second call) with compile reported separately; GPU work is
    block_until_ready'd so we time real compute.

Precision note: the reference is numpy float64 (CPU); scuds2 is timed in float32
(the practical GPU mode) AND float64. The f32 numbers are what you'd deploy;
the f64 numbers are the precision-matched comparison.

Run: `python scripts/benchmark.py`
"""

import contextlib
import io as _io
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))


def _find_eudirscms():
    """Locate the EuDirSCMS reference (zhangyk8/EuDirSCMS), or None.

    Third-party repo kept outside this tree. Set EUDIRSCMS_PATH to its checkout
    (repo root or the WeightedDirSCMS dir); we also probe ~/hobby/refs/EuDirSCMS.
    Probes WeightedDirSCMS/ before the bare root (the weighted SCMS_fun.py is the
    one we ported and benchmark against).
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
HAVE_REF = _REF_DIR is not None
if HAVE_REF:
    sys.path.insert(0, _REF_DIR)

import jax  # noqa: E402

K_ITERS = 20          # fixed iterations per run
M_SEEDS = 150         # seeds
N_SIZES = [1000, 5000, 20000, 50000]
H = 0.3
REPEAT = 3            # warm repeats (min taken)


def make_data(n, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.0, 2.0 * np.pi, size=n)
    xy = np.stack([s, np.sin(s)], axis=1) + rng.normal(scale=0.10, size=(n, 2))
    return xy.astype(np.float64)


def time_reference(data, seeds, k):
    import SCMS_fun
    # eps tiny so nothing early-stops; max_iter=k forces exactly k-1 update steps
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(_io.StringIO()):
        SCMS_fun.SCMS_Log_KDE(seeds.copy(), data, d=1, h=H, eps=1e-30,
                              max_iter=k, wt=None, stop_cri="proj_grad")
    return time.perf_counter() - t0


def time_scuds2(data, seeds, k, dtype):
    import jax.numpy as jnp
    from scuds2 import StreamRidge

    d = np.asarray(data, dtype)
    s = np.asarray(seeds, dtype)

    def one_fit():
        sr = StreamRidge(pos=d, h=H, f_h=np.inf, d=1)
        # tol=0 -> err<0 never true -> runs full max_iter (k); converge_frac=100
        res = sr.fit(seeds=s, tol=0.0, max_iter=k, converge_frac=100.0)
        res.coords.block_until_ready()
        return res

    t0 = time.perf_counter(); one_fit(); compile_t = time.perf_counter() - t0  # cold
    warm = []
    for _ in range(REPEAT):
        t0 = time.perf_counter(); one_fit(); warm.append(time.perf_counter() - t0)
    return min(warm), compile_t


def main():
    print(f"device: {jax.devices()[0]}   K={K_ITERS} iters   M={M_SEEDS} seeds   "
          f"f_h=inf (exact)\n")
    if not HAVE_REF:
        print("[note] EuDirSCMS reference not found (set EUDIRSCMS_PATH or place "
              "it at ~/hobby/refs/EuDirSCMS);\n"
              "       timing scuds2 only, ref column shown as nan.\n")
    # x64 must be set before any tracing; do f64 pass first, then f32 in subprocess?
    # Simpler: time numpy + scuds2-f32 here (x64 off). f64 is run via env flag.
    f64 = os.environ.get("SCUDS2_BENCH_F64") == "1"
    if f64:
        jax.config.update("jax_enable_x64", True)
        dtype = np.float64
        label = "scuds2 f64 (GPU)"
    else:
        dtype = np.float32
        label = "scuds2 f32 (GPU)"

    hdr = f"{'N':>8} {'numpy ref (s)':>14} {label+' (s)':>20} {'speedup':>9} {'jit (s)':>9}"
    print(hdr); print("-" * len(hdr))
    rng = np.random.default_rng(1)
    for n in N_SIZES:
        data = make_data(n)
        seeds = data[rng.choice(n, size=M_SEEDS, replace=False)].copy()
        t_ref = time_reference(data, seeds, K_ITERS) if HAVE_REF else float("nan")
        t_jax, t_compile = time_scuds2(data, seeds, K_ITERS, dtype)
        print(f"{n:>8} {t_ref:>14.3f} {t_jax:>20.4f} {t_ref/t_jax:>8.1f}x {t_compile:>9.2f}")


if __name__ == "__main__":
    main()
