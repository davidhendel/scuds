"""Shared asymmetry metrics + uncertainty helpers for the SCUDS bake-offs.

Each metric takes a centered 1-D cross-section ``y`` and returns a scalar (odd
under reflection y->-y, except ``m_mu`` which is a non-negative magnitude).

Significance / uncertainty machinery
------------------------------------
- ``metric_z``       : sign-flip (reflection) symmetric-null S/N  (detection).
- ``bootstrap_sigma``: resample the box points -> sampling sigma of the metric.
- ``jackknife_sigma``: delete-1 sigma (cheap; exact for sum-based stats).
- ``mu_sigma_analytic``: Weinberg-style coefficient-covariance delta method for
  sigma(mu) -- the closed form the 2019 paper's discussion gestured at.

Set the module RNG with ``seed_rng(k)`` for reproducibility.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

_RNG = np.random.default_rng(7)


def seed_rng(k):
    global _RNG
    _RNG = np.random.default_rng(k)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def m_skew(y):
    return float(stats.skew(y))


def m_lskew(y):
    x = np.sort(y); n = x.size
    j = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    return float(l3 / l2) if l2 != 0 else 0.0


def m_medcouple(y):
    if y.size > 800:                  # O(n^2) memory: cap before the pairwise matrix
        y = _RNG.choice(y, 800, replace=False)
    m = np.median(y)
    lo = y[y <= m] - m
    hi = y[y >= m] - m
    if lo.size == 0 or hi.size == 0:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        H = (hi[None, :] + lo[:, None]) / (hi[None, :] - lo[:, None])
    H = H[np.isfinite(H)]
    return float(np.median(H)) if H.size else 0.0


def m_signedrank(y):
    return float(np.sum(np.sign(y) * stats.rankdata(np.abs(y))))


def m_folded_ranksum(y):
    r = stats.rankdata(np.abs(y))
    right, left = y > 0, y < 0
    if right.sum() == 0 or left.sum() == 0:
        return 0.0
    return float(r[right].mean() - r[left].mean())


def m_triples(y, n_tri=8000):
    n = y.size
    idx = _RNG.integers(0, n, size=(n_tri, 3))
    a, b, c = y[idx[:, 0]], y[idx[:, 1]], y[idx[:, 2]]
    f = np.sign(a + b - 2 * c) + np.sign(a + c - 2 * b) + np.sign(b + c - 2 * a)
    return float(f.mean())


def m_edge_sidedness(y, bw=None):
    try:
        kde = stats.gaussian_kde(y, bw_method=bw)
    except Exception:
        return 0.0
    g = np.linspace(y.min(), y.max(), 200)
    slope = np.gradient(kde(g), g)
    tot = abs(slope.min()) + abs(slope.max())
    return float((abs(slope.min()) - abs(slope.max())) / tot) if tot > 0 else 0.0


def _mu_coeffs(y, m=5):
    half = np.percentile(np.abs(y), 99) + 1e-9
    phi = np.clip(y / half, -1, 1) * np.pi
    j = np.arange(1, m + 1)[:, None]
    a = np.sum(np.cos(j * phi[None, :]), axis=1)
    b = np.sum(np.sin(j * phi[None, :]), axis=1)
    return a, b, phi, half


def m_mu(y):
    a, b, _, _ = _mu_coeffs(y)
    s, asy = np.sum(np.abs(a)), np.sum(np.abs(b))
    return float(asy / (s + asy)) if (s + asy) > 0 else 0.0


METRICS = [
    ("skew", m_skew, "C"),
    ("L-skew", m_lskew, "C"),
    ("medcouple", m_medcouple, "C"),
    ("signed-rank", m_signedrank, "A"),
    ("folded-rank", m_folded_ranksum, "A"),
    ("triples", m_triples, "A"),
    ("edge-grad", m_edge_sidedness, "C"),
    ("mu(orth)", m_mu, "ref"),
]
METRIC_FNS = dict((n, f) for n, f, _ in METRICS)
KIND = dict((n, k) for n, _, k in METRICS)


def color_for(kind):
    return {"A": "#1f77b4", "C": "#d62728", "ref": "#555555"}[kind]


# --------------------------------------------------------------------------
# significance + uncertainty
# --------------------------------------------------------------------------
def metric_z(fn, y, B=300):
    """Sign-flip symmetric-null S/N for statistic fn on centered y."""
    s0 = fn(y)
    null = np.array([fn(y * _RNG.choice((-1.0, 1.0), size=y.size)) for _ in range(B)])
    sd = null.std()
    return s0, (0.0 if sd == 0 else (s0 - null.mean()) / sd)


def bootstrap_sigma(fn, y, B=150):
    """Sampling sigma of fn via nonparametric bootstrap of the box points."""
    n = y.size
    vals = np.array([fn(y[_RNG.integers(0, n, n)]) for _ in range(B)])
    return float(vals.std())


def jackknife_sigma(fn, y):
    """Delete-1 jackknife sigma (cheap; exact-ish for sum-based statistics)."""
    n = y.size
    if n > 800:                       # safety net only; callers pass a common n
        y = _RNG.choice(y, 800, replace=False); n = 800
    vals = np.array([fn(np.delete(y, i)) for i in range(n)])
    return float(np.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2)))


def mu_sigma_analytic(y, m=5):
    """Closed-form sigma(mu) via the orthogonal-series coefficient covariance.

    C = [a_1..a_m, b_1..b_m] = sum_i c_i  with  c_i = [cos(j phi_i), sin(j phi_i)].
    Under an iid-count model Cov(C) = sum c_i c_i^T - (sum c_i)(sum c_i)^T / n,
    and sigma^2(mu) = g^T Cov(C) g with the delta-method gradient of
    mu = S_asym/(S_sym+S_asym), S_sym=sum|a|, S_asym=sum|b|.
    """
    a, b, phi, _ = _mu_coeffs(y, m)
    j = np.arange(1, m + 1)[:, None]
    C = np.vstack([np.cos(j * phi[None, :]), np.sin(j * phi[None, :])])  # (2m, n)
    cov = C @ C.T - np.outer(C.sum(1), C.sum(1)) / y.size                # (2m,2m)
    Ssym, Sasy = np.sum(np.abs(a)), np.sum(np.abs(b))
    Stot = Ssym + Sasy
    if Stot == 0:
        return 0.0
    g = np.concatenate([-np.sign(a) * Sasy / Stot**2,
                        np.sign(b) * Ssym / Stot**2])
    var = float(g @ cov @ g)
    return float(np.sqrt(max(var, 0.0)))
