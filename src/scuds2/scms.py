"""Subspace-Constrained Mean Shift core: the SCMS step, the fit loop, and the
public ``StreamRidge`` API.

Ported from EuDirSCMS ``WeightedDirSCMS/SCMS_fun.py::SCMS_Log_KDE`` (log-density,
weighted, Gaussian) with the production defaults from CRISPy folded in:
``f_h=5`` distance mask (in ``kde.py``), scale-invariant convergence error, and
a ``converge_frac`` percentile outer-stop.

Per-seed iteration:

    g, H, ms = ∇log p, H log p, mean-shift     (from PointKDE)
    eigh(H) -> ascending eigenpairs
    V_⊥     = eigvecs of the (D-d) smallest eigenvalues   (normal subspace)
    P       = V_⊥ V_⊥ᵀ
    update  : x <- x + P·ms
    converge: ‖P·g‖ / ‖g‖ < tol                (scale-invariant)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .bandwidth import resolve_bandwidth
from .kde import PointKDE, kde_terms
from .seeding import make_seeds


@dataclass
class RidgeResult:
    """Per-converged-seed SCMS output (design hook 2.1, PLAN.md §2.1).

    coords:      (M, D)     ridge position
    eigvals:     (M, D)     log-Hessian eigenvalues, ascending
    eigvecs:     (M, D, D)  corresponding eigenvectors (columns)
    log_density: (M,)       log p̂ at the converged point (up to a constant)
    proj_grad:   (M,)       terminal scale-invariant convergence error
    converged:   (M,)       bool: reached tol within max_iter
    """

    coords: jnp.ndarray
    eigvals: jnp.ndarray
    eigvecs: jnp.ndarray
    log_density: jnp.ndarray
    proj_grad: jnp.ndarray
    converged: jnp.ndarray

    def __len__(self):
        return self.coords.shape[0]

    def select(self, mask):
        """Return a new RidgeResult keeping only the points where ``mask`` is True."""
        mask = np.asarray(mask)
        return RidgeResult(
            coords=self.coords[mask],
            eigvals=self.eigvals[mask],
            eigvecs=self.eigvecs[mask],
            log_density=self.log_density[mask],
            proj_grad=self.proj_grad[mask],
            converged=self.converged[mask],
        )


def ridge_quality(result):
    """Eigenvalue-ratio ridge strength ``q`` per ridge point (PLAN.md §4.4).

    From the log-Hessian eigenvalues (ascending: ``λ_norm = λ[0]`` the
    most-negative normal-direction curvature, ``λ_tang = λ[-1]`` the tangential):

        q = clip(1 - |λ_tang| / |λ_norm|, 0, 1)

    q→1 on a clean ridge (tangentially flat), q→0 on an isotropic mode or flat
    region. Returns an ``(M,)`` array.
    """
    evals = np.asarray(result.eigvals)
    lam_norm = np.abs(evals[:, 0])
    lam_tang = np.abs(evals[:, -1])
    with np.errstate(divide="ignore", invalid="ignore"):
        q = 1.0 - lam_tang / lam_norm
    q = np.where(lam_norm > 0, q, 0.0)        # flat everywhere -> not a ridge
    return np.clip(q, 0.0, 1.0)


def filter_ridge(result, density_percentile=None, log_density_min=None,
                 min_quality=None, converged_only=False):
    """Filter a ``RidgeResult`` by density, ridge quality, and/or convergence.

    density_percentile: drop the bottom X% by ``log_density`` (scale-invariant;
        preferred over an absolute cut since log-density is only defined up to a
        normalization constant).
    log_density_min: absolute lower bound on ``log_density``.
    min_quality: lower bound on ``ridge_quality`` (``q`` is already a 0–1 ratio,
        so this is an absolute threshold).
    converged_only: also drop seeds that never converged.

    Returns a new ``RidgeResult``. All cuts combine with AND; ``None`` skips a cut.
    """
    logp = np.asarray(result.log_density)
    keep = np.ones(logp.shape[0], dtype=bool)
    if converged_only:
        keep &= np.asarray(result.converged)
    if density_percentile is not None:
        keep &= logp >= np.percentile(logp, density_percentile)
    if log_density_min is not None:
        keep &= logp >= log_density_min
    if min_quality is not None:
        keep &= ridge_quality(result) >= min_quality
    return result.select(keep)


def unique_modes(coords, tol=1e-3):
    """Greedy dedup of converged ridge points into distinct modes.

    Euclidean-distance variant of EuDirSCMS ``Utility_fun.py::Unique_Modes``
    (the reference uses a directional cosine cut; for D=2 Euclidean ridges a
    plain distance cut is the right analogue — PLAN.md §7 "simple cut for v1").

    coords: (M, D) array. Returns ``(unique_coords (K, D), labels (M,))`` where
    ``labels[i]`` is the cluster index of point ``i``.
    """
    pts = np.asarray(coords)
    m = pts.shape[0]
    reps = []                       # representative coords per cluster
    rep_idx = []                    # index of the representative point
    labels = np.empty(m, dtype=int)
    tol2 = tol * tol
    for i in range(m):
        assigned = -1
        for c, r in enumerate(reps):
            if np.sum((pts[i] - r) ** 2) <= tol2:
                assigned = c
                break
        if assigned < 0:
            assigned = len(reps)
            reps.append(pts[i])
            rep_idx.append(i)
        labels[i] = assigned
    return pts[rep_idx], labels


def _seed_step(x, data, w, h, f_h, d):
    """One SCMS update for a single seed. Returns (x_new, err)."""
    _, g, hess, ms = kde_terms(x, data, w, h, f_h)
    evals, evecs = jnp.linalg.eigh(hess)          # ascending eigenvalues
    dim = x.shape[0]
    Vp = evecs[:, : dim - d]                       # (D, D-d) normal subspace
    proj = Vp @ Vp.T
    gnorm = jnp.linalg.norm(g)
    err = jnp.linalg.norm(proj @ g) / jnp.where(gnorm > 0, gnorm, 1.0)
    x_new = x + proj @ ms
    finite = jnp.all(jnp.isfinite(x_new))          # empty neighbourhood -> freeze
    x_new = jnp.where(finite, x_new, x)
    err = jnp.where(finite, err, jnp.inf)
    return x_new, err


def _seed_diagnostics(x, data, w, h, f_h):
    """Full spectral diagnostics at a seed: (log_p, eigvals, eigvecs, err_grad)."""
    log_p, g, hess, _ = kde_terms(x, data, w, h, f_h)
    evals, evecs = jnp.linalg.eigh(hess)
    return log_p, evals, evecs, g


@partial(jax.jit, static_argnums=(6, 7))
def _fit_loop(seeds, data, w, h, f_h, tol, d, max_iter, converge_frac):
    """Iterate SCMS to convergence. Returns (coords, converged, err)."""
    step = jax.vmap(lambda x: _seed_step(x, data, w, h, f_h, d))
    frac = converge_frac / 100.0

    def cond(carry):
        _, conv, it = carry
        return (it < max_iter) & (jnp.mean(conv) < frac)

    def body(carry):
        X, conv, it = carry
        Xn, err = step(X)
        X2 = jnp.where(conv[:, None], X, Xn)       # frozen once converged
        conv2 = conv | (err < tol)
        return X2, conv2, it + 1

    init = (seeds, jnp.zeros(seeds.shape[0], dtype=bool), 0)
    X, conv, _ = jax.lax.while_loop(cond, body, init)
    _, err = step(X)
    return X, conv, err


class StreamRidge:
    """Standalone SCMS ridge finder (PLAN.md §1).

        sr = StreamRidge(pos=arr_xy, mass=mass)   # (N,2), (N,)
        sr.fit(seed_strategy="data")
        ridge = sr.ridge                          # RidgeResult

    Parameters
    ----------
    pos:  (N, D) sample positions.
    mass: (N,) per-point weights; defaults to all-ones.
    h:    bandwidth — None (Silverman), scalar, or (N,) array (hook 2.3).
    f_h:  distance cutoff in units of h (CRISPy default 5.0; inf disables).
    d:    ridge dimension (default 1).
    """

    def __init__(self, pos, mass=None, h=None, f_h=5.0, d=1):
        self.pos = jnp.asarray(pos, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
        n = self.pos.shape[0]
        self.mass = jnp.ones(n, self.pos.dtype) if mass is None else jnp.asarray(mass, self.pos.dtype)
        self.f_h = float(f_h)
        self.d = int(d)
        h_resolved = resolve_bandwidth(h, self.pos)
        self.h = jnp.broadcast_to(jnp.asarray(h_resolved, self.pos.dtype), (n,))
        self.kde = PointKDE(self.pos, self.mass, self.h, self.f_h)
        self.ridge: RidgeResult | None = None

    def fit(self, seeds=None, seed_strategy="data", n_seeds=None, key=0,
            tol=1e-5, max_iter=1000, converge_frac=99.0, seed_batch=None,
            seed_density_percentile=None, seed_log_density_min=None):
        """Run SCMS from the given (or strategy-generated) seeds.

        seed_batch: if set, process seeds in chunks of this many at a time to
        bound GPU memory. The per-seed work is O(N) in data points, so
        ``vmap`` over all seeds at once costs O(M·N); with N≈1e6 that overflows.
        Chunking trades a Python loop for bounded memory. ``None`` = one batch.

        seed_density_percentile / seed_log_density_min: drop low-density seeds
        *before* SCMS (PLAN.md §4.1). Low-density seeds sit on flat regions with
        a weak Hessian eigengap, drift instead of converging, and waste
        iterations. Percentile is scale-invariant (preferred); the absolute cut
        is an escape hatch. Both default off; if both set, they combine (AND).

        Stores and returns a ``RidgeResult``.
        """
        if seeds is None:
            seeds = make_seeds(self.pos, strategy=seed_strategy, n_seeds=n_seeds, key=key)
        seeds = jnp.asarray(seeds, self.pos.dtype)

        if seed_density_percentile is not None or seed_log_density_min is not None:
            seeds = self._density_cut_seeds(
                seeds, seed_density_percentile, seed_log_density_min, seed_batch)

        if seed_batch is None or seed_batch >= seeds.shape[0]:
            self.ridge = self._fit_batch(seeds, tol, max_iter, converge_frac)
            return self.ridge

        parts = [
            self._fit_batch(seeds[i:i + seed_batch], tol, max_iter, converge_frac)
            for i in range(0, seeds.shape[0], seed_batch)
        ]
        self.ridge = RidgeResult(
            coords=jnp.concatenate([p.coords for p in parts]),
            eigvals=jnp.concatenate([p.eigvals for p in parts]),
            eigvecs=jnp.concatenate([p.eigvecs for p in parts]),
            log_density=jnp.concatenate([p.log_density for p in parts]),
            proj_grad=jnp.concatenate([p.proj_grad for p in parts]),
            converged=jnp.concatenate([p.converged for p in parts]),
        )
        return self.ridge

    def _fit_batch(self, seeds, tol, max_iter, converge_frac):
        """Run the SCMS loop + diagnostics on one batch of seeds."""
        coords, converged, err = _fit_loop(
            seeds, self.pos, self.mass, self.h, self.f_h,
            float(tol), self.d, int(max_iter), float(converge_frac),
        )
        diag = jax.vmap(lambda x: _seed_diagnostics(x, self.pos, self.mass, self.h, self.f_h))
        log_p, evals, evecs, _ = diag(coords)
        return RidgeResult(
            coords=coords,
            eigvals=evals,
            eigvecs=evecs,
            log_density=log_p,
            proj_grad=err,
            converged=converged,
        )

    def _seed_log_density(self, seeds, seed_batch=None):
        """log p̂ at each seed (chunked to bound memory like the fit loop)."""
        lp = jax.vmap(lambda x: kde_terms(x, self.pos, self.mass, self.h, self.f_h)[0])
        if seed_batch is None or seed_batch >= seeds.shape[0]:
            return lp(seeds)
        return jnp.concatenate([
            lp(seeds[i:i + seed_batch]) for i in range(0, seeds.shape[0], seed_batch)
        ])

    def _density_cut_seeds(self, seeds, percentile, log_density_min, seed_batch):
        """Drop low-density seeds before SCMS (PLAN.md §4.1)."""
        logp = np.asarray(self._seed_log_density(seeds, seed_batch))
        keep = np.ones(logp.shape[0], dtype=bool)
        if percentile is not None:
            keep &= logp >= np.percentile(logp, percentile)
        if log_density_min is not None:
            keep &= logp >= log_density_min
        return seeds[jnp.asarray(keep)]
