"""Gaussian point-KDE: the only thing the SCMS step depends on.

Design hook 2.4 (PLAN.md): the SCMS update needs, per query point ``x``:

    log p(x),   grad = ∇ log p(x),   hess = H log p(x),

plus the mean-shift vector ``ms = m(x) - x`` used as the update step.

Math (general per-point bandwidth ``h_i``; reduces exactly to the EuDirSCMS
reference ``SCMS_Log_KDE`` when ``h`` is a scalar):

    k_i   = w_i · h_i^-D · exp(-||x - x_i||² / (2 h_i²))   (f_h-masked)
    S     = Σ k_i
    g     = Σ k_i (x_i - x)/h_i²  / S                       = ∇ log p
    ms    = Σ k_i (x_i - x)/h_i²  / Σ(k_i / h_i²)           = m(x) - x
    H     = Σ k_i (x-x_i)(x-x_i)ᵀ/h_i⁴ / S
            - (Σ k_i/h_i²)/S · I  -  g gᵀ                   = H log p

For scalar ``h`` this gives ``ms = h²·g`` and the reference's exact gradient,
Hessian, and (up to an additive constant) log-density.

The ``f_h`` cutoff (CRISPy's ``f_h=5``) zeroes contributions from points
farther than ``f_h · h`` — a GPU-friendly stand-in for a KD-tree. Set
``f_h=jnp.inf`` to include every point (used by the parity test for an exact
match against the reference).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax.numpy as jnp


def kde_terms(x, data, w, h, f_h):
    """All SCMS-relevant KDE quantities at a single query point ``x``.

    x:    (D,)      query point
    data: (N, D)    sample points
    w:    (N,)      per-point weights (mass)
    h:    (N,)      per-point bandwidth (scalar callers pass a broadcast array)
    f_h:  scalar    distance cutoff in units of h

    Returns ``(log_p, g, hess, ms)`` with shapes ``((), (D,), (D, D), (D,))``.
    """
    n, dim = data.shape
    diff = x - data                      # (N, D)  = x - x_i
    h_col = h[:, None]                    # (N, 1)
    sq = jnp.sum((diff / h_col) ** 2, axis=1)        # (N,)  ||(x-x_i)/h_i||²
    inv_h2 = 1.0 / h ** 2                             # (N,)
    cnorm = h ** (-dim)                               # (N,)  Gaussian h^-D factor

    k = w * cnorm * jnp.exp(-sq / 2.0)               # (N,)
    k = jnp.where(sq <= f_h ** 2, k, 0.0)            # f_h distance mask
    S = jnp.sum(k)

    k_h2 = k * inv_h2                                # (N,)  k_i / h_i²
    g_num = jnp.sum(k_h2[:, None] * (-diff), axis=0)  # (D,)  Σ k_i (x_i-x)/h_i²
    denom_ms = jnp.sum(k_h2)                          # Σ k_i / h_i²

    g = g_num / S                                     # ∇ log p
    ms = g_num / denom_ms                             # m(x) - x

    k_h4 = k * inv_h2 ** 2                            # (N,)  k_i / h_i⁴
    H1 = jnp.einsum("n,ni,nj->ij", k_h4, diff, diff) / S
    hess = H1 - (denom_ms / S) * jnp.eye(dim) - jnp.outer(g, g)

    log_p = jnp.log(S) - jnp.log(jnp.sum(w)) - 0.5 * dim * math.log(2.0 * math.pi)
    return log_p, g, hess, ms


@dataclass
class PointKDE:
    """Gaussian sum over weighted data points (PLAN.md §2.4 ``PointKDE``).

    data: (N, D) sample positions.
    weights: (N,) per-point weights (mass). Defaults to all-ones.
    h: (N,) per-point bandwidth, already resolved by ``bandwidth.resolve_bandwidth``
       and broadcast to ``(N,)`` by ``StreamRidge``.
    f_h: distance cutoff in units of ``h`` (default 5.0; ``inf`` disables it).
    """

    data: jnp.ndarray
    weights: jnp.ndarray
    h: jnp.ndarray
    f_h: float = 5.0

    def terms(self, x):
        """``(log_p, grad, hess, ms)`` at query point ``x`` (shape ``(D,)``)."""
        return kde_terms(x, self.data, self.weights, self.h, self.f_h)

    def log_p_grad_hess(self, x):
        """Hook-2.4 interface: ``(log_p, grad, hess)`` at ``x``."""
        log_p, g, hess, _ = self.terms(x)
        return log_p, g, hess
