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


def kde_terms(x, data, w, h, f_h, kernel="gaussian"):
    """All SCMS-relevant KDE quantities at a single query point ``x``.

    x:    (D,)      query point
    data: (N, D)    sample points
    w:    (N,)      per-point weights (mass)
    h:    (N,)      per-point bandwidth (scalar callers pass a broadcast array)
    f_h:  scalar    distance cutoff in units of h (Gaussian only; biweight is compact)
    kernel: "gaussian" (default) or "biweight" (compact quartic). Static.

    Returns ``(log_p, g, hess, ms)`` with shapes ``((), (D,), (D, D), (D,))``.
    """
    if kernel == "biweight":
        return _kde_terms_biweight(x, data, w, h)
    return _kde_terms_gaussian(x, data, w, h, f_h)


def _kde_terms_gaussian(x, data, w, h, f_h):
    # D=2 (the port's use case) takes a fully elementwise path that XLA fuses into
    # a streaming reduction — no `(N,D)` diff / no einsum, so vmapped over M seeds
    # it never materialises the `(M,N,D)` block. Machine-eps identical to the
    # general path (kde_kernel_lab.py); ~12× faster and ~90× less peak memory, so
    # full-N fits no longer need `seed_batch`. D≠2 falls back to the einsum form.
    if data.shape[1] == 2:
        return _kde_terms_gaussian_d2(x, data, w, h, f_h)
    return _kde_terms_gaussian_nd(x, data, w, h, f_h)


def _kde_terms_gaussian_d2(x, data, w, h, f_h):
    """Elementwise Gaussian KDE terms for D=2 — fused (N,)-reductions, no einsum."""
    dx = x[0] - data[:, 0]                            # (N,)  components of x - x_i
    dy = x[1] - data[:, 1]
    inv_h2 = 1.0 / (h * h)                            # (N,)  1/h² = h^-D for D=2
    sq = (dx * dx + dy * dy) * inv_h2                 # (N,)  ||(x-x_i)/h_i||²

    k = w * (h ** (-2)) * jnp.exp(-0.5 * sq)         # (N,)  Gaussian h^-D weight
    k = jnp.where(sq <= f_h ** 2, k, 0.0)            # f_h distance mask
    S = jnp.sum(k)

    k_h2 = k * inv_h2                                 # k_i / h_i²
    gnx = jnp.sum(k_h2 * (-dx))                       # Σ k_i (x_i-x)/h_i²
    gny = jnp.sum(k_h2 * (-dy))
    denom_ms = jnp.sum(k_h2)
    gx, gy = gnx / S, gny / S                         # ∇ log p

    k_h4 = k * inv_h2 * inv_h2                        # k_i / h_i⁴
    H00 = jnp.sum(k_h4 * dx * dx)                     # Σ k_i (x-x_i)_a (x-x_i)_b / h⁴
    H01 = jnp.sum(k_h4 * dx * dy)
    H11 = jnp.sum(k_h4 * dy * dy)
    h00 = H00 / S - denom_ms / S - gx * gx           # H log p = H1 - (Σk/h²/S)I - g gᵀ
    h01 = H01 / S - gx * gy
    h11 = H11 / S - denom_ms / S - gy * gy

    g = jnp.array([gx, gy])
    ms = jnp.array([gnx / denom_ms, gny / denom_ms]) # m(x) - x
    hess = jnp.array([[h00, h01], [h01, h11]])
    log_p = jnp.log(S) - jnp.log(jnp.sum(w)) - math.log(2.0 * math.pi)  # 0.5·D·log2π, D=2
    return log_p, g, hess, ms


def _kde_terms_gaussian_nd(x, data, w, h, f_h):
    """General-D Gaussian KDE terms (einsum Hessian). D≠2 fallback."""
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


def _kde_terms_biweight(x, data, w, h):
    """Biweight / quartic compact kernel  K(s) = (1 - s)^2  for s<1, else 0,
    with s = ||(x - x_i)/h||^2.  Smooth (C^1) with constant K'' = 2, so the
    log-density Hessian is anisotropic and SCMS has a well-defined ridge
    direction -- unlike Epanechnikov/uniform (K'' = 0 -> isotropic interior
    Hessian).  Hard support |x - x_i| < h replaces the Gaussian's f_h mask.

        p   ∝ Σ (1-s)^2,            g = ∇log p = ∇p / S
        ∇p  = Σ -4 (1-s) d_i / h^2  (d_i = x - x_i)
        Hp  = Σ [ 8 d_i d_i^T / h^4  -  4 (1-s)/h^2 I ]   (in-support only)
        ms  = Σ (1-s)(x_i - x) / Σ (1-s)
    """
    n, dim = data.shape
    diff = x - data                                   # d_i = x - x_i
    inv_h2 = 1.0 / h ** 2
    s = jnp.sum((diff / h[:, None]) ** 2, axis=1)     # ||(x-x_i)/h||²
    in_sup = s < 1.0
    base = jnp.where(in_sup, w * h ** (-dim), 0.0)    # masked amplitude
    u = jnp.where(in_sup, 1.0 - s, 0.0)               # (1-s)_+

    S = jnp.sum(base * u ** 2)
    gw = base * u * inv_h2                            # base·(1-s)/h²  (shadow weight)
    Sgw = jnp.sum(gw)
    grad_num = jnp.sum(gw[:, None] * (-diff), axis=0)  # Σ base(1-s)(x_i-x)/h²
    g = 4.0 * grad_num / S                            # ∇log p  (∇p = 4·grad_num)
    ms = grad_num / Sgw                               # mean-shift m(x)-x

    Hp = (8.0 * jnp.einsum("n,ni,nj->ij", base * inv_h2 ** 2, diff, diff)
          - 4.0 * Sgw * jnp.eye(dim))
    hess = Hp / S - jnp.outer(g, g)

    log_p = jnp.log(S) - jnp.log(jnp.sum(w))          # up to an additive constant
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
    kernel: str = "gaussian"

    def terms(self, x):
        """``(log_p, grad, hess, ms)`` at query point ``x`` (shape ``(D,)``)."""
        return kde_terms(x, self.data, self.weights, self.h, self.f_h, self.kernel)

    def log_p_grad_hess(self, x):
        """Hook-2.4 interface: ``(log_p, grad, hess)`` at ``x``."""
        log_p, g, hess, _ = self.terms(x)
        return log_p, g, hess
