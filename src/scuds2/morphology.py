"""Ridge morphology: the two pieces kept from the legacy ``scuds/mspy.py``
(flagged KEEP in scfgpu/PROJECT.md), ported to plain numpy post-processing on a
``RidgeResult`` + the original data — no C extension, no SCFBI, no astropy.

- ``gen_test_set``: rotate the data into the local ridge frame at one ridge
  point and select a box around it (along-ridge ``box_para`` × across ``box_perp``).
- ``get_stats_orth``: per ridge point, measure the sin/cos asymmetry of the
  across-stream cross-section profile (``mu_ratio`` — high = asymmetric).

Reference: ``scuds/mspy.py`` ``gen_test_set`` (line 542) and ``get_stats_orth``
(line 279). The legacy code rotates by the stored ridge eigenvector
``theta = arctan2(v0, v1)``; here the caller passes that axis vector explicitly
(use the ridge-normal eigenvector, ``RidgeResult.eigvecs[..., 0]``).

``mu_sigma_box`` is the jittable/vmappable JAX twin of ``gen_test_set`` +
``get_stats_orth`` for one ridge point: it does the rotate→box-mask→orthogonal-
series μ as masked reductions (no gather/sort/percentile), and also returns the
closed-form σ(μ) from the coefficient covariance. ``StreamRidge.fit(morphology=
True)`` fuses it into the GPU fit. It matches ``get_stats_orth`` to float
precision (see tests/test_morphology.py).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def gen_test_set(pos, center, axis_vec, box_perp=8.0, box_para=4.0):
    """Data points near one ridge point, rotated into its local frame.

    pos:      (N, 2) data positions.
    center:   (2,) the ridge-point coordinate.
    axis_vec: (2,) local ridge axis (the eigenvector); rotation is
              ``theta = arctan2(axis_vec[0], axis_vec[1])`` to match mspy.
    box_para: full along-ridge box width (selects on rotated x).
    box_perp: full across-ridge box width (selects on rotated y).

    Returns ``(along, perp)``: rotated coordinates of the selected points.
    """
    pos = np.asarray(pos)
    theta = np.arctan2(axis_vec[0], axis_vec[1])
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    d = pos - np.asarray(center)                      # (N, 2)
    rd = d @ rot.T                                     # rotate each row
    along, perp = rd[:, 0], rd[:, 1]
    sel = ((along > -box_para / 2.0) & (along < box_para / 2.0) &
           (perp > -box_perp / 2.0) & (perp < box_perp / 2.0))
    return along[sel], perp[sel]


def _orth_asymmetry(perp, nterms=5, box_perp=8.0):
    """sin/cos asymmetry of a 1-D cross-section profile (mspy get_stats_orth)."""
    rebase = perp * (2.0 * np.pi / box_perp)           # box -> one full period
    j = np.arange(1, nterms + 1)[:, None]              # (nterms, 1)
    aj = np.sum(np.cos(j * rebase[None, :]), axis=1)   # cosine (symmetric) terms
    bj = np.sum(np.sin(j * rebase[None, :]), axis=1)   # sine (asymmetric) terms
    mag_sym = np.sum(np.abs(aj))
    mag_asym = np.sum(np.abs(bj))
    mag_tot = mag_sym + mag_asym
    mu = mag_asym / mag_tot if mag_tot > 0 else np.nan
    return mag_sym, mag_asym, mu


def get_stats_orth(ridge_coords, ridge_axes, pos, nterms=5,
                   box_perp=8.0, box_para=4.0, min_pts=5):
    """Per-ridge-point cross-section asymmetry statistics.

    ridge_coords: (M, 2) ridge positions (e.g. ``RidgeResult.coords``).
    ridge_axes:   (M, 2) per-point local axis vectors (e.g. the ridge-normal
                  eigenvector ``RidgeResult.eigvecs[:, :, 0]``).
    pos:          (N, 2) original data positions.

    Returns a dict with arrays ``indexes, mag_sym, mag_asym, mag_tot, mu_ratio``
    (one entry per ridge point that had >= ``min_pts`` data points in its box)
    plus scalar ``mean_morph`` / ``median_morph``.
    """
    ridge_coords = np.asarray(ridge_coords)
    ridge_axes = np.asarray(ridge_axes)
    pos = np.asarray(pos)

    idx, sym, asym, tot, mu = [], [], [], [], []
    for i in range(ridge_coords.shape[0]):
        _, perp = gen_test_set(pos, ridge_coords[i], ridge_axes[i],
                               box_perp=box_perp, box_para=box_para)
        if perp.size < min_pts:
            continue
        s, a, m = _orth_asymmetry(perp, nterms=nterms, box_perp=box_perp)
        idx.append(i)
        sym.append(s)
        asym.append(a)
        tot.append(s + a)
        mu.append(m)

    mu = np.array(mu)
    return {
        "indexes": np.array(idx, dtype=int),
        "mag_sym": np.array(sym),
        "mag_asym": np.array(asym),
        "mag_tot": np.array(tot),
        "mu_ratio": mu,
        "mean_morph": float(np.nanmean(mu)) if mu.size else np.nan,
        "median_morph": float(np.nanmedian(mu)) if mu.size else np.nan,
    }


def mu_sigma_box(x, axis, data, box_perp=8.0, box_para=4.0, m=5):
    """Orthogonal-series asymmetry ``mu`` + analytic ``sigma(mu)`` at one ridge
    point — the jittable/vmappable JAX twin of ``gen_test_set`` + ``get_stats_orth``.

    x:    (D,)    ridge position.
    axis: (D,)    ridge-normal eigenvector (``eigvecs[..., 0]``); the box/rebase
                  use ``theta = arctan2(axis[0], axis[1])`` as in ``gen_test_set``.
    data: (N, D)  sample positions (D=2).
    box_perp/box_para: across/along-ridge box widths (paper fiducials 4h / 2h).
    m:    number of orthogonal-series terms (paper m=5; static for jit).

    Instead of gathering the box points (a variable-length array — not jittable),
    every data point is rotated into the ridge frame and an in-box **mask** weights
    the reductions (the same trick as the ``f_h`` KDE mask). Returns ``(mu, sigma)``;
    both ``nan`` if the box holds <= ``m`` points.

    ``mu = Σ|b_j| / Σ(|a_j|+|b_j|)``  with  ``a_j,b_j = Σ_box cos/sin(j·φ)``,
    ``φ = perp·(2π/box_perp)`` (the paper's ``(y_min,y_max)→(−π,π)`` map).
    ``sigma`` is the delta-method ``√(gᵀ Cov(C) g)`` for the coefficient vector
    ``C=[cos(jφ); sin(jφ)]`` under an iid-count model (the Weinberg-style
    closed form — no bootstrap). Counts are unweighted, matching ``get_stats_orth``.
    """
    theta = jnp.arctan2(axis[0], axis[1])
    c, s = jnp.cos(theta), jnp.sin(theta)
    rot = jnp.array([[c, -s], [s, c]])
    rd = (data - x) @ rot.T                          # (N, 2): rotate each row
    along, perp = rd[:, 0], rd[:, 1]
    in_box = (jnp.abs(along) < box_para / 2.0) & (jnp.abs(perp) < box_perp / 2.0)
    w = in_box.astype(rd.dtype)                       # masked (unweighted) counts
    neff = jnp.sum(w)

    rebase = perp * (2.0 * jnp.pi / box_perp)
    j = jnp.arange(1, m + 1)[:, None]                 # (m, 1)
    cos = jnp.cos(j * rebase[None, :])                # (m, N)
    sin = jnp.sin(j * rebase[None, :])
    a = jnp.sum(cos * w[None, :], axis=1)             # (m,)
    b = jnp.sum(sin * w[None, :], axis=1)
    Ssym, Sasy = jnp.sum(jnp.abs(a)), jnp.sum(jnp.abs(b))
    Stot = Ssym + Sasy
    mu = Sasy / Stot

    C = jnp.concatenate([cos, sin], axis=0)           # (2m, N)
    Cw = C * w[None, :]
    Csum = jnp.sum(Cw, axis=1)
    cov = Cw @ C.T - jnp.outer(Csum, Csum) / neff     # iid-count coefficient cov
    g = jnp.concatenate([-jnp.sign(a) * Sasy / Stot ** 2,
                         jnp.sign(b) * Ssym / Stot ** 2])
    sigma = jnp.sqrt(jnp.clip(g @ cov @ g, 0.0, None))

    ok = neff > m
    return jnp.where(ok, mu, jnp.nan), jnp.where(ok, sigma, jnp.nan)


def _mu_smooth(theta, center, data, box_perp, box_para, m, tau):
    """μ with a *logistic* box mask — differentiable in the box geometry
    (rotation ``theta`` and ``center``), unlike the hard-edged ``mu_sigma_box``.
    ``tau`` is the edge-softening scale. Used only for the autodiff sensitivities
    below; the reported μ value still comes from the hard-mask kernel."""
    c, s = jnp.cos(theta), jnp.sin(theta)
    rot = jnp.array([[c, -s], [s, c]])
    rd = (data - center) @ rot.T
    along, perp = rd[:, 0], rd[:, 1]
    w = (jax.nn.sigmoid((box_para / 2.0 - jnp.abs(along)) / tau)
         * jax.nn.sigmoid((box_perp / 2.0 - jnp.abs(perp)) / tau))
    rebase = perp * (2.0 * jnp.pi / box_perp)
    j = jnp.arange(1, m + 1)[:, None]
    a = jnp.sum(jnp.cos(j * rebase[None, :]) * w[None, :], axis=1)
    b = jnp.sum(jnp.sin(j * rebase[None, :]) * w[None, :], axis=1)
    Ssym, Sasy = jnp.sum(jnp.abs(a)), jnp.sum(jnp.abs(b))
    return Sasy / (Ssym + Sasy)


def mu_geometry_sensitivities(x, axis, data, box_perp=8.0, box_para=4.0, m=5, tau=None):
    """``(dmu/dtheta, dmu/dn)`` — μ's first-order sensitivity to the box angle and
    to a ridge shift *along the normal* — by autodiff of the smooth-mask μ.

    The delta-method geometry error is then resampling-free:

        sigma_geom^2 = (dmu/dtheta)^2 sigma_theta^2 + (dmu/dn)^2 sigma_center^2

    added in quadrature to the counting ``sigma`` from ``mu_sigma_box``.
    ``tau`` defaults to ``box_perp/30`` (the mask edge-softening scale)."""
    if tau is None:
        tau = box_perp / 30.0
    theta0 = jnp.arctan2(axis[0], axis[1])
    g_theta = jax.grad(_mu_smooth, argnums=0)(theta0, x, data, box_perp, box_para, m, tau)
    g_center = jax.grad(_mu_smooth, argnums=1)(theta0, x, data, box_perp, box_para, m, tau)
    n_hat = axis / jnp.linalg.norm(axis)
    return g_theta, g_center @ n_hat


def geom_sigma_mu(x, evecs, evals, data, w, h, box_perp=8.0, box_para=4.0, m=5,
                  f_h=5.0, tau=None):
    """Analytic geometry contribution to σ(μ) — propagate the ridge *angle* and
    *position* uncertainty into μ by the delta method, no resampling:

        sigma_geom^2 = (dμ/dθ)^2 σ_θ^2 + (dμ/dn)^2 σ_c^2

    σ_θ: normal-eigenvector angle SE from the off-diagonal log-Hessian noise over
         the eigengap (perturbation theory).
    σ_c: ridge-position SE along the normal, the 1-D KDE mode-location SE.
    dμ/dθ, dμ/dn: autodiff sensitivities (``mu_geometry_sensitivities``).

    x: ridge point (D,). ``evecs``/``evals``: its log-Hessian eigenpairs (ascending,
    from the SCMS diagnostics). ``data`` (N,D), ``w`` (N,), ``h`` (N,): the KDE.
    Returns ``(sigma_theta, sigma_center, sigma_geom)``. Jittable / vmappable.
    """
    if tau is None:
        tau = box_perp / 30.0
    v_n = evecs[:, 0]                         # normal (smallest eigenvalue)
    v_t = evecs[:, -1]                        # tangent (largest)
    gap = jnp.abs(evals[-1] - evals[0])

    d = data - x                              # x_i - x  (sign cancels in the products)
    ih2 = 1.0 / h ** 2
    sq = jnp.sum((d / h[:, None]) ** 2, axis=1)
    k = jnp.where(sq <= f_h ** 2, w * jnp.exp(-sq / 2.0), 0.0)
    wi = k / jnp.sum(k)

    # σ_θ: per-point off-diagonal log-Hessian term q = (v_t·d)(v_n·d)/h^4
    q = (d @ v_t) * (d @ v_n) * ih2 ** 2
    s = jnp.sum(wi * q)
    sigma_theta = jnp.sqrt(jnp.sum(wi ** 2 * (q - s) ** 2)) / jnp.where(gap > 0, gap, jnp.inf)

    # σ_c: 1-D KDE mode-location SE along the normal, over the box
    along, perp = d @ v_t, d @ v_n
    bw = ((jnp.abs(along) < box_para / 2) & (jnp.abs(perp) < box_perp / 2)).astype(d.dtype)
    nb = jnp.sum(bw)
    Kh = jnp.exp(-perp ** 2 * ih2 / 2.0)
    gp = (-perp * ih2) * Kh                   # ∝ p'(0)
    gpp = ((perp ** 2 * ih2 - 1.0) * ih2) * Kh  # ∝ p''(0)
    mean_gp = jnp.sum(bw * gp) / nb
    var_gp = jnp.sum(bw * (gp - mean_gp) ** 2) / nb
    mean_gpp = jnp.sum(bw * gpp) / nb
    sigma_c = jnp.sqrt(var_gp / nb) / jnp.where(mean_gpp != 0, jnp.abs(mean_gpp), jnp.inf)

    g_theta, g_n = mu_geometry_sensitivities(x, v_n, data, box_perp, box_para, m, tau)
    sigma_geom = jnp.sqrt((g_theta * sigma_theta) ** 2 + (g_n * sigma_c) ** 2)
    return sigma_theta, sigma_c, sigma_geom
