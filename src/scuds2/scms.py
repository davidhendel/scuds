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
from .grid import bin_to_super_particles
from .kde import PointKDE, kde_terms
from .morphology import geom_sigma_mu, mu_sigma_box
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
    mu:           (M,)      orthogonal-series asymmetry morphology, or None
    sigma_mu:     (M,)      closed-form 1σ on ``mu`` from counting noise, or None
    sigma_mu_geom:(M,)      1σ on ``mu`` from ridge geometry (angle+position), or None

    ``mu``/``sigma_mu`` are populated by ``StreamRidge.fit(morphology=True)``;
    ``sigma_mu_geom`` additionally by ``fit(morphology=True, geometry=True)``
    (PLAN.md §4.11 / §4.4). The total 1σ is ``hypot(sigma_mu, sigma_mu_geom)``.
    """

    coords: jnp.ndarray
    eigvals: jnp.ndarray
    eigvecs: jnp.ndarray
    log_density: jnp.ndarray
    proj_grad: jnp.ndarray
    converged: jnp.ndarray
    mu: jnp.ndarray | None = None
    sigma_mu: jnp.ndarray | None = None
    sigma_mu_geom: jnp.ndarray | None = None

    def __len__(self):
        return self.coords.shape[0]

    def select(self, mask):
        """Return a new RidgeResult keeping only the points where ``mask`` is True."""
        mask = np.asarray(mask)
        take = lambda a: None if a is None else a[mask]
        return RidgeResult(
            coords=self.coords[mask],
            eigvals=self.eigvals[mask],
            eigvecs=self.eigvecs[mask],
            log_density=self.log_density[mask],
            proj_grad=self.proj_grad[mask],
            converged=self.converged[mask],
            mu=take(self.mu),
            sigma_mu=take(self.sigma_mu),
            sigma_mu_geom=take(self.sigma_mu_geom),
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


def _seed_step(x, data, w, h, f_h, d, kernel, hessian):
    """One SCMS update for a single seed. Returns (x_new, err)."""
    _, g, hess, ms = kde_terms(x, data, w, h, f_h, kernel)
    # "covariance" = helit's 2nd-moment Hessian E_w[(x-x_i)(x-x_i)^T]-I (drops the
    # log-density -g g^T term); "logdensity" (default) keeps it (Ozertem-Erdogmus).
    hess = hess + jnp.outer(g, g) if hessian == "covariance" else hess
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


def _seed_diagnostics(x, data, w, h, f_h, kernel, hessian):
    """Full spectral diagnostics at a seed: (log_p, eigvals, eigvecs, err_grad)."""
    log_p, g, hess, _ = kde_terms(x, data, w, h, f_h, kernel)
    hess = hess + jnp.outer(g, g) if hessian == "covariance" else hess
    evals, evecs = jnp.linalg.eigh(hess)
    return log_p, evals, evecs, g


@partial(jax.jit, static_argnums=(6, 7, 9, 10))
def _fit_loop(seeds, data, w, h, f_h, tol, d, max_iter, converge_frac, kernel, hessian):
    """Iterate SCMS to convergence. Returns (coords, converged, err)."""
    step = jax.vmap(lambda x: _seed_step(x, data, w, h, f_h, d, kernel, hessian))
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
    grid_cell: spatial reduction for the SCMS density (PLAN.md §4.9 — the *hybrid*
        default). ``"auto"`` (default) bins ``pos``/``mass`` to weighted super-particles
        at ``≈ h/3`` **when N > grid_min_n**, else runs raw; ``None`` forces the exact
        full-data path; a ``float`` is an explicit cell size. The full-resolution data
        is always retained (``full_pos``/``full_mass``, ``n_full``) so morphology can
        measure μ on full data regardless of the grid (``fit(morphology="full")``).
    grid_min_n: N above which ``grid_cell="auto"`` kicks in (default 50_000).

    Entry points: ``StreamRidge(pos, mass, ...)`` for particles,
    ``StreamRidge.from_image(image, cell, ...)`` for pixel input (a gridded particle
    set *is* an image), ``io.from_scfgpu_snap(...)`` for snapshots.
    """

    def __init__(self, pos, mass=None, h=None, f_h=5.0, d=1, kernel="gaussian",
                 hessian="logdensity", grid_cell="auto", grid_min_n=50_000):
        dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        # full-resolution data — kept for morphology (μ is measured on full data,
        # not the grid; see mu_grid_test.py / PLAN.md §4.9).
        self.full_pos = jnp.asarray(pos, dt)
        self.n_full = int(self.full_pos.shape[0])
        self.full_mass = (jnp.ones(self.n_full, dt) if mass is None
                          else jnp.asarray(mass, dt))
        self.f_h = float(f_h)
        self.d = int(d)
        self.kernel = str(kernel)            # "gaussian" or "biweight" (compact)
        self.hessian = str(hessian)          # "logdensity" (default) or "covariance" (helit-style)

        h_resolved = jnp.asarray(resolve_bandwidth(h, self.full_pos), dt)
        h_med = float(jnp.median(jnp.atleast_1d(h_resolved)))
        self.grid_cell = self._resolve_grid_cell(grid_cell, h_med, self.n_full, grid_min_n)

        if self.grid_cell is None:                       # raw-data SCMS
            self.pos, self.mass = self.full_pos, self.full_mass
        else:                                            # bin to super-particles
            gp, gw = bin_to_super_particles(np.asarray(self.full_pos),
                                            np.asarray(self.full_mass), self.grid_cell)
            self.pos, self.mass = jnp.asarray(gp, dt), jnp.asarray(gw, dt)
            if h_resolved.ndim == 1:                     # per-point h can't map to cells
                h_resolved = jnp.asarray(h_med, dt)
        n = self.pos.shape[0]
        self.h = jnp.broadcast_to(h_resolved, (n,))
        self.kde = PointKDE(self.pos, self.mass, self.h, self.f_h, self.kernel)
        self.ridge: RidgeResult | None = None
        self._full_tree = None               # lazy cKDTree on full_pos (morphology="full")

    @staticmethod
    def _resolve_grid_cell(grid_cell, h_med, n, grid_min_n):
        if grid_cell is None:
            return None
        if isinstance(grid_cell, str):
            if grid_cell != "auto":
                raise ValueError(f"grid_cell str must be 'auto', got {grid_cell!r}")
            return h_med / 3.0 if n > grid_min_n else None
        return float(grid_cell)

    @classmethod
    def from_image(cls, image, cell=1.0, origin=(0.0, 0.0), threshold=0.0, **kwargs):
        """Build from a 2-D image: each pixel with intensity > ``threshold`` becomes a
        weighted point at its (x, y) centre, with ``mass = intensity`` (the CRISPy
        image-input analogue). A gridded particle set *is* an image, so the pixels are
        already the reduced representation — ``grid_cell`` defaults to ``None`` here.

        image: (ny, nx) array.  cell: pixel size in position units.
        origin: (x, y) of pixel (0,0)'s lower corner.  threshold: skip dim pixels.
        """
        image = np.asarray(image)
        iy, ix = np.nonzero(image > threshold)
        inten = np.asarray(image[iy, ix], float)
        ox, oy = origin
        pos = np.stack([ox + (ix + 0.5) * cell, oy + (iy + 0.5) * cell], axis=1)
        kwargs.setdefault("grid_cell", None)   # pixels are already super-particles
        return cls(pos=pos, mass=inten, **kwargs)

    def fit(self, seeds=None, seed_strategy="data", n_seeds=None, key=0,
            tol=1e-3, max_iter=1000, converge_frac=99.0,
            seed_density_percentile=None, seed_log_density_min=None,
            morphology=False, geometry=False, box_perp=None, box_para=None, n_terms=5):
        """Run SCMS from the given (or strategy-generated) seeds.

        Seeds run in a single vmapped pass — the elementwise KDE (kde.py) and the
        super-particle grid (``grid_cell``) keep memory flat, so the old
        ``seed_batch`` chunking is gone.

        tol: scale-invariant projected-gradient convergence threshold. Default 1e-3 —
        the ridge *position* has stabilised to <0.01·h long before proj_grad reaches
        1e-3 (PLAN.md §4.13 profiling), so a tighter tol just burns iterations. Use a
        smaller value (e.g. 1e-5) for a hard-converged ridge.

        seed_density_percentile / seed_log_density_min: drop low-density seeds
        *before* SCMS (PLAN.md §4.1). Low-density seeds sit on flat regions with
        a weak Hessian eigengap, drift instead of converging, and waste
        iterations. Percentile is scale-invariant (preferred); the absolute cut
        is an escape hatch. Both default off; if both set, they combine (AND).

        morphology: compute the orthogonal-series asymmetry ``mu`` + closed-form
        counting ``sigma_mu`` per ridge point (PLAN.md §4.11) using the ridge-normal
        eigenvector for the box orientation. ``True`` / ``"full"`` measures μ on the
        **full-resolution data** (``full_pos``, via a KD-tree box gather when gridded —
        the validated hybrid, mu_grid_test.py); ``"grid"`` uses the (possibly gridded)
        SCMS points — faster but a degraded proxy when ``grid_cell`` is active.
        ``box_perp``/``box_para`` default to the paper fiducials 4h/2h; ``n_terms`` is m.

        geometry: additionally propagate the ridge angle/position uncertainty into μ
        by the analytic delta method (``morphology.geom_sigma_mu``), populating
        ``RidgeResult.sigma_mu_geom`` (computed on the SCMS points). Needs morphology.

        Stores and returns a ``RidgeResult``.
        """
        if seeds is None:
            seeds = make_seeds(self.pos, strategy=seed_strategy, n_seeds=n_seeds, key=key)
        seeds = jnp.asarray(seeds, self.pos.dtype)

        if seed_density_percentile is not None or seed_log_density_min is not None:
            seeds = self._density_cut_seeds(
                seeds, seed_density_percentile, seed_log_density_min)

        morph = None
        mode = "full" if morphology is True else morphology
        if mode:
            if mode not in ("full", "grid"):
                raise ValueError(f"morphology must be False/True/'full'/'grid', got {mode!r}")
            h_med = float(jnp.median(self.h))
            morph = (float(box_perp) if box_perp is not None else 4.0 * h_med,
                     float(box_para) if box_para is not None else 2.0 * h_med,
                     int(n_terms), bool(geometry), mode)

        self.ridge = self._fit_batch(seeds, tol, max_iter, converge_frac, morph)
        return self.ridge

    def _fit_batch(self, seeds, tol, max_iter, converge_frac, morph=None):
        """Run the SCMS loop + diagnostics (+ optional morphology) on one batch."""
        coords, converged, err = _fit_loop(
            seeds, self.pos, self.mass, self.h, self.f_h,
            float(tol), self.d, int(max_iter), float(converge_frac), self.kernel, self.hessian,
        )
        # jax.jit each post-loop vmap: the elementwise KDE fuses (no (M,N) block)
        # only *inside* jit — un-jitted vmap dispatches op-by-op and OOMs on full N.
        diag = jax.jit(jax.vmap(lambda x: _seed_diagnostics(
            x, self.pos, self.mass, self.h, self.f_h, self.kernel, self.hessian)))
        log_p, evals, evecs, _ = diag(coords)
        mu = sigma_mu = sigma_mu_geom = None
        if morph is not None:
            box_perp, box_para, m, geometry, mode = morph
            normals = evecs[:, :, 0]                # ridge-normal eigenvector
            if mode == "full" and self.grid_cell is not None:
                # hybrid: ridge found on the grid, μ measured on full data (KD-tree box)
                mu, sigma_mu = self._morphology_full(coords, normals, box_perp, box_para, m)
            else:                                  # raw "full" (full == pos) or "grid"
                morph_fn = jax.jit(jax.vmap(
                    lambda x, ax: mu_sigma_box(x, ax, self.pos, box_perp, box_para, m)))
                mu, sigma_mu = morph_fn(coords, normals)
            if geometry:
                geom_fn = jax.jit(jax.vmap(lambda x, ev, el: geom_sigma_mu(
                    x, ev, el, self.pos, self.mass, self.h, box_perp, box_para, m, self.f_h)[2]))
                sigma_mu_geom = geom_fn(coords, evecs, evals)
        return RidgeResult(
            coords=coords,
            eigvals=evals,
            eigvecs=evecs,
            log_density=log_p,
            proj_grad=err,
            converged=converged,
            mu=mu,
            sigma_mu=sigma_mu,
            sigma_mu_geom=sigma_mu_geom,
        )

    def _morphology_full(self, coords, normals, box_perp, box_para, m,
                         k_cap=6000, point_batch=2048):
        """μ + counting σ measured on the FULL-resolution data (the hybrid path).

        Ridge points were found on the super-particle grid; μ — an unweighted count
        statistic that the grid degrades (mu_grid_test.py) — is measured here over
        ``full_pos`` via a KD-tree box gather, then ``mu_sigma_box`` per point.

        Over-dense boxes (> ``k_cap`` points, e.g. the pericentre core) are uniformly
        subsampled to bound memory: μ is a count *ratio*, invariant to uniform
        subsampling (the counting σ is then slightly conservative there). Ridge points
        are processed in ``point_batch`` chunks so peak memory is ``point_batch·k_cap``.
        """
        try:
            from scipy.spatial import cKDTree
        except ImportError as e:                  # pragma: no cover
            raise ImportError("morphology='full' with grid_cell needs scipy (cKDTree); "
                              "use morphology='grid' or install scipy") from e
        fp = np.asarray(self.full_pos)
        if self._full_tree is None:
            self._full_tree = cKDTree(fp)
        cnp = np.asarray(coords); nrm = np.asarray(normals)
        rad = float(np.hypot(box_perp / 2.0, box_para / 2.0)) + 1e-6   # box circumradius
        lists = self._full_tree.query_ball_point(cnp, rad, workers=-1)
        counts = np.fromiter((len(l) for l in lists), int, cnp.shape[0])
        K = int(min(k_cap, max(int(counts.max()), 1)))
        rng = np.random.default_rng(0)
        dt = self.full_pos.dtype
        fn = jax.jit(jax.vmap(lambda x, ax, dd: mu_sigma_box(x, ax, dd, box_perp, box_para, m)))
        mus, sigs = [], []
        for s in range(0, cnp.shape[0], point_batch):            # chunk ridge points
            ls = lists[s:s + point_batch]; cb = cnp[s:s + point_batch]
            idx = np.zeros((cb.shape[0], K), np.int64)
            valid = np.zeros((cb.shape[0], K), bool)
            for i, l in enumerate(ls):
                l = np.asarray(l, np.int64)
                if l.size > K:
                    l = rng.choice(l, K, replace=False)          # uniform subsample (μ-invariant)
                idx[i, :l.size] = l; valid[i, :l.size] = True
            nbr = fp[idx]
            nbr = np.where(valid[..., None], nbr, cb[:, None, :] + 10.0 * box_perp)  # pad outside box
            mu_b, sig_b = fn(jnp.asarray(cb, dt), jnp.asarray(nrm[s:s + point_batch], dt),
                             jnp.asarray(nbr, dt))
            mus.append(mu_b); sigs.append(sig_b)
        return jnp.concatenate(mus), jnp.concatenate(sigs)

    def _seed_log_density(self, seeds):
        """log p̂ at each seed (single vmapped pass)."""
        lp = jax.jit(jax.vmap(
            lambda x: kde_terms(x, self.pos, self.mass, self.h, self.f_h, self.kernel)[0]))
        return lp(seeds)

    def _density_cut_seeds(self, seeds, percentile, log_density_min):
        """Drop low-density seeds before SCMS (PLAN.md §4.1)."""
        logp = np.asarray(self._seed_log_density(seeds))
        keep = np.ones(logp.shape[0], dtype=bool)
        if percentile is not None:
            keep &= logp >= np.percentile(logp, percentile)
        if log_density_min is not None:
            keep &= logp >= log_density_min
        return seeds[jnp.asarray(keep)]
