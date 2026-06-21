"""Uncertainty + geometry-error study for the SCUDS asymmetry metrics.

Two questions the bake-off left open:

1. sigma(metric) from finite counts -- how well do we even know mu / the rank
   stats?  Compare bootstrap vs jackknife vs the closed-form coefficient-
   covariance sigma(mu)  (fig: unc_sigma_estimators.png).

2. Geometry error -- the ridge sits at an uncertain position and its box is at an
   uncertain *angle* (the eigenvector, sharpness set by the Hessian eigengap).
   Propagate both into each metric and compare that "geometry" sigma to the
   "counting" sigma  (fig: unc_geometry.png).  This uses *real* scuds2 SCMS ridge
   points + neighborhoods, so it needs an actual SCF snapshot.

Swap the sim with  --sim /path/to/snaps  (or the SCUDS_SIM env var).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import jax
import jax.numpy as jnp
from scipy import stats

import matplotlib
matplotlib.use("Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/claude-1000/mpl")
import matplotlib.pyplot as plt

import asymmetry_metrics as M
import sim_sources as S
from scuds2.morphology import mu_geometry_sensitivities, mu_sigma_box, _mu_smooth

OUT = "/home/david/hobby/scuds/scripts/figs"
RNG = np.random.default_rng(11)
SNAP121 = "/home/david/hobby/scfgpu/runs/run_20260618_234530/snaps/snap_0036360.npz"


def center_on_ridge(samples):
    """Subtract the KDE-argmax (the operative SCMS ridge) from a 1-D sample."""
    s = np.asarray(samples, float)
    g = np.linspace(s.min(), s.max(), 500)
    ridge = g[np.argmax(stats.gaussian_kde(s)(g))]
    return s - ridge


# --------------------------------------------------------------------------
# geometry: log-density Hessian normal angle (numpy; matches scuds2 kde_terms)
# --------------------------------------------------------------------------
def log_hess_normal_angle(x, pts, h):
    diff = np.asarray(pts) - np.asarray(x)            # xi - x
    k = np.exp(-np.sum(diff ** 2, axis=1) / (2 * h ** 2))
    S_ = k.sum()
    if S_ <= 0:
        return 0.0
    ih2 = 1.0 / h ** 2
    g = (k[:, None] * diff).sum(0) * ih2 / S_
    H1 = np.einsum("n,ni,nj->ij", k * ih2 ** 2, diff, diff) / S_
    H = H1 - (k.sum() * ih2 / S_) * np.eye(2) - np.outer(g, g)
    evals, evecs = np.linalg.eigh(H)
    n = evecs[:, 0]                                   # smallest eigenvalue = normal
    return float(np.arctan2(n[0], n[1]))


def sigma_theta(nb, h, B=80):
    """Normal-angle sigma at a ridge point via bootstrap of its neighborhood.

    The normal is an eigenvector (orientation, mod pi), so dispersion is the
    *circular* std of the doubled angle, halved -- NOT a plain std (which is
    meaningless across the +-pi wrap)."""
    loc = nb["local"]
    if loc.shape[0] < 20:
        return 0.0
    ang = np.array([
        log_hess_normal_angle(nb["coord"], loc[RNG.integers(0, loc.shape[0], loc.shape[0])], h)
        for _ in range(B)])
    R = np.hypot(np.cos(2 * ang).mean(), np.sin(2 * ang).mean())
    return float(0.5 * np.sqrt(max(-2.0 * np.log(max(R, 1e-12)), 0.0)))


def sigma_center(perp, h=None, B=80):
    """Ridge-position sigma along the normal via bootstrap of the 1-D KDE argmax.

    ``h`` forces the kernel bandwidth to the *SCMS* bandwidth (else scipy's Scott
    rule, which on a broad soft-edge profile makes the mode jumpy and inflates the
    estimate — that mismatch was the bug in the first geometry figure)."""
    if perp.size < 20:
        return 0.0
    locs = []
    g = np.linspace(perp.min(), perp.max(), 300)
    bw = None if h is None else h / (np.std(perp) + 1e-9)
    for _ in range(B):
        bs = perp[RNG.integers(0, perp.size, perp.size)]
        try:
            locs.append(g[np.argmax(stats.gaussian_kde(bs, bw_method=bw)(g))])
        except Exception:
            pass
    return float(np.std(locs)) if locs else 0.0


def geometry_mc(nb, h, box_perp, box_para, s_theta, s_center, K=120, ncap=300):
    """sigma_geometry per metric: perturb angle ~N(0,s_theta) and center along the
    normal ~N(0,s_center), re-extract the cross-section, recompute each metric."""
    vals = {n: [] for n, _, _ in M.METRICS}
    for _ in range(K):
        th = nb["theta"] + RNG.normal(0, s_theta)
        perp = S.extract_perp(nb["local"], nb["coord"], th, box_perp, box_para)
        if perp.size < 30:
            continue
        perp = perp - np.median(perp) - RNG.normal(0, s_center)   # center jitter
        if perp.size > ncap:
            perp = RNG.choice(perp, ncap, replace=False)
        for name, fn, _ in M.METRICS:
            vals[name].append(fn(perp))
    return {n: (float(np.std(v)) if len(v) > 2 else 0.0) for n, v in vals.items()}


# --------------------------------------------------------------------------
# figure 1: sigma estimators (counting noise) on radial cross-sections
# --------------------------------------------------------------------------
def fig_sigma_estimators(sim):
    xs, fname = S.radial_cross_sections(sim, n_shells=2)
    # add a synthetic symmetric + asymmetric control for context
    xs = ([{"label": "synthetic stream", "samples": RNG.normal(0, 8, 4000)}] +
          [{"label": x["label"], "samples": x["samples"]} for x in xs])

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    labels = [x["label"] for x in xs]
    xpos = np.arange(len(xs))

    # cross-sections are ~6e4 points; cap to a common size BEFORE any sigma work
    # (medcouple is O(n^2) in memory). Fixed n => all three estimators (and the
    # jackknife) compared at equal n; the true cross-section sigma scales ~1/sqrt(n).
    NCAP = 600
    ys = []
    for x in xs:
        s = np.asarray(x["samples"], float)
        if s.size > NCAP:
            s = RNG.choice(s, NCAP, replace=False)
        ys.append(center_on_ridge(s))

    # panel 1: mu +/- sigma from three estimators
    mu_v, b_, j_, a_ = [], [], [], []
    for y in ys:
        mu_v.append(M.m_mu(y))
        b_.append(M.bootstrap_sigma(M.m_mu, y))
        j_.append(M.jackknife_sigma(M.m_mu, y))
        a_.append(M.mu_sigma_analytic(y))
    for off, sig, lab, col in [(-0.22, b_, "bootstrap", "C0"),
                               (0.0, j_, "jackknife", "C1"),
                               (0.22, a_, "analytic (coef-cov)", "C2")]:
        ax[0].errorbar(xpos + off, mu_v, yerr=sig, fmt="o", color=col,
                       capsize=4, label=lab)
    ax[0].set_xticks(xpos); ax[0].set_xticklabels(labels, rotation=20, ha="right")
    ax[0].set_ylabel("mu  +/-  sigma(mu)"); ax[0].set_title("sigma(mu): 3 estimators agree?")
    ax[0].legend(fontsize=8)

    # panel 2: sigma(mu) values compared directly
    w = 0.25
    ax[1].bar(xpos - w, b_, w, label="bootstrap", color="C0")
    ax[1].bar(xpos, j_, w, label="jackknife", color="C1")
    ax[1].bar(xpos + w, a_, w, label="analytic", color="C2")
    ax[1].set_xticks(xpos); ax[1].set_xticklabels(labels, rotation=20, ha="right")
    ax[1].set_ylabel("sigma(mu)"); ax[1].set_title("sigma(mu) estimator comparison")
    ax[1].legend(fontsize=8)

    # panel 3: relative sigma of signed-rank & medcouple (boot vs jack)
    for mi, (name, fn) in enumerate([("signed-rank", M.m_signedrank),
                                     ("medcouple", M.m_medcouple)]):
        rb, rj = [], []
        for y in ys:
            v = abs(fn(y)) + 1e-9
            rb.append(M.bootstrap_sigma(fn, y) / v)
            rj.append(M.jackknife_sigma(fn, y) / v)
        ax[2].plot(xpos, rb, "o-", label=f"{name} boot", color=f"C{mi}")
        ax[2].plot(xpos, rj, "s--", label=f"{name} jack", color=f"C{mi}")
    ax[2].set_xticks(xpos); ax[2].set_xticklabels(labels, rotation=20, ha="right")
    ax[2].set_ylabel("relative sigma  (sigma / |stat|)")
    ax[2].set_title("rank/robust: bootstrap vs jackknife")
    ax[2].legend(fontsize=8)

    fig.suptitle(f"Counting-noise sigma of the asymmetry metrics  ({fname})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "unc_sigma_estimators.png")


# --------------------------------------------------------------------------
# figure 2: geometry error propagation on real SCMS ridge points
# --------------------------------------------------------------------------
def fig_geometry(sim, h=15.0, box_perp=30.0, box_para=14.0):
    nbs, P, shell_r, fname = S.scms_neighborhoods(sim, n_points=8, nb_radius=60.0,
                                                  h=h, proj=(0, 2))
    print(f"SCMS shell r={shell_r:.0f}: {len(nbs)} ridge points used; "
          f"median quality={np.median([d['quality'] for d in nbs]):.2f}, "
          f"eigengap={np.median([d['eigengap'] for d in nbs]):.3f}")
    names = [n for n, _, _ in M.METRICS]
    sig_count = {n: [] for n in names}
    sig_geom = {n: [] for n in names}
    sth, sctr = [], []
    detail = None
    for k, nb in enumerate(nbs):
        perp0 = S.extract_perp(nb["local"], nb["coord"], nb["theta"], box_perp, box_para)
        if perp0.size < 60:
            continue
        perp0 = perp0 - np.median(perp0)
        s_th = sigma_theta(nb, h)
        s_c = sigma_center(perp0, h)
        sth.append(s_th); sctr.append(s_c)
        gm = geometry_mc(nb, h, box_perp, box_para, s_th, s_c)
        yc = perp0 if perp0.size <= 400 else RNG.choice(perp0, 400, replace=False)
        for n in names:
            sig_count[n].append(M.bootstrap_sigma(M.METRIC_FNS[n], yc))
            sig_geom[n].append(gm[n])
        if detail is None and s_th > 0:
            detail = (nb, s_th, s_c, perp0)

    print(f"  sigma_theta median = {np.degrees(np.median(sth)):.1f} deg, "
          f"sigma_center median = {np.median(sctr):.2f}")
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    # panel 1: median counting vs geometry sigma per metric (relative to counting)
    xpos = np.arange(len(names))
    cnt = np.array([np.median(sig_count[n]) for n in names])
    geo = np.array([np.median(sig_geom[n]) for n in names])
    ratio = geo / np.where(cnt > 0, cnt, np.nan)
    cols = [M.color_for(M.KIND[n]) for n in names]
    ax[0].bar(xpos, ratio, color=cols)
    ax[0].axhline(1, color="k", lw=0.8, ls="--", label="geometry = counting")
    ax[0].set_xticks(xpos); ax[0].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax[0].set_ylabel("sigma_geometry / sigma_counting")
    ax[0].set_title(f"Which metrics are geometry-limited?\n"
                    f"(median over {len(sth)} ridge pts; sigma_theta~{np.median(sth):.3f} rad, "
                    f"sigma_center~{np.median(sctr):.2f})")
    ax[0].legend(fontsize=8)

    # panel 2: sensitivity of mu & signed-rank to angle perturbation, +/- sigma_theta
    if detail is not None:
        nb, s_th, s_c, perp0 = detail
        # box angle only matters mod pi; show a plausible error window, capped
        rng_th = min(max(3 * s_th, 0.15), 0.6)
        dth = np.linspace(-rng_th, rng_th, 15)
        mu_c, sr_c = [], []
        for d in dth:
            perp = S.extract_perp(nb["local"], nb["coord"], nb["theta"] + d,
                                  box_perp, box_para)
            perp = perp - np.median(perp)
            if perp.size > 300:
                perp = RNG.choice(perp, 300, replace=False)
            _, zmu = M.metric_z(M.m_mu, perp, B=80)
            _, zsr = M.metric_z(M.m_signedrank, perp, B=80)
            mu_c.append(zmu); sr_c.append(zsr)
        ax[1].plot(dth, mu_c, "o-", color=M.color_for("ref"), label="mu z")
        ax[1].plot(dth, sr_c, "s-", color=M.color_for("A"), label="signed-rank z")
        ax[1].axvspan(-s_th, s_th, color="0.85", label="+/- sigma_theta")
        ax[1].axvline(0, color="k", lw=0.6)
        ax[1].set_xlabel("box-angle perturbation  [rad]")
        ax[1].set_ylabel("metric z (S/N)")
        ax[1].set_title("Sensitivity to the box angle (one ridge point)")
        ax[1].legend(fontsize=8)
    fig.suptitle(f"Geometry error propagation on real SCMS ridge points  ({fname})",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "unc_geometry.png")


# --------------------------------------------------------------------------
# figure 3: ANALYTIC (resampling-free) geometry sigma vs the bootstrap/MC baseline
# --------------------------------------------------------------------------
def sigma_center_analytic(perp, h):
    """1-D KDE mode-location SE along the normal: sqrt(Var(p')/n)/|p''| at the
    ridge. Kernel normalisation cancels in the ratio. Resampling-free σ_center."""
    u = np.asarray(perp)
    if u.size < 10:
        return np.nan
    Kh = np.exp(-u ** 2 / (2 * h ** 2))
    gp = (-u / h ** 2) * Kh                       # ∝ p'(0) per point
    gpp = ((u ** 2 / h ** 2 - 1) / h ** 2) * Kh   # ∝ p''(0) per point
    ppp = gpp.mean()
    return float(np.sqrt(gp.var() / u.size) / abs(ppp)) if ppp != 0 else np.nan


def sigma_theta_analytic(nb, h):
    """Leading-order eigenvector-angle SE: σ_θ ≈ sqrt(Var(v_tᵀ δH₁ v_n)) / Δλ,
    the per-point variance of the off-diagonal log-Hessian term over the eigengap.
    Resampling-free counterpart of the bootstrap ``sigma_theta``."""
    pts = np.asarray(nb["local"]); x = np.asarray(nb["coord"])
    if pts.shape[0] < 10:
        return np.nan
    diff = pts - x
    k = np.exp(-np.sum(diff ** 2, axis=1) / (2 * h ** 2))
    S_ = k.sum()
    if S_ <= 0:
        return np.nan
    ih2 = 1.0 / h ** 2
    g = (k[:, None] * diff).sum(0) * ih2 / S_
    H1 = np.einsum("n,ni,nj->ij", k * ih2 ** 2, diff, diff) / S_
    H = H1 - (k.sum() * ih2 / S_) * np.eye(2) - np.outer(g, g)
    evals, evecs = np.linalg.eigh(H)
    gap = abs(evals[1] - evals[0])
    vn, vt = evecs[:, 0], evecs[:, 1]
    q = (diff @ vt) * (diff @ vn) * ih2 ** 2      # per-point H1 off-diagonal kernel
    w = k / S_
    s = np.sum(w * q)
    return float(np.sqrt(np.sum(w ** 2 * (q - s) ** 2)) / gap) if gap > 0 else np.nan


def mc_mu_geom(nb, box_perp, box_para, s_theta, s_center, m=5, tau=None, K=120):
    """Monte-Carlo σ_geom(μ) under the *same smooth-mask μ* the autodiff
    differentiates: perturb box angle ~N(0,s_theta) and move the box center along
    the normal ~N(0,s_center), recompute ``_mu_smooth``. Using one consistent
    (differentiable) box on both sides makes delta-method vs MC a like-for-like
    test — no hard-edge mismatch. Vmapped over the K draws for speed."""
    if tau is None:
        tau = box_perp / 30.0
    nrm = np.array([np.sin(nb["theta"]), np.cos(nb["theta"])])
    ths = nb["theta"] + RNG.normal(0, s_theta, K)
    cs = nb["coord"][None, :] + RNG.normal(0, s_center, K)[:, None] * nrm[None, :]
    local = jnp.asarray(nb["local"])
    f = jax.vmap(lambda th, c: _mu_smooth(th, c, local, box_perp, box_para, m, tau))
    vals = np.asarray(f(jnp.asarray(ths), jnp.asarray(cs)))
    return float(np.nanstd(vals))


def fig_geometry_analytic(sim, h=15.0, box_perp=30.0, box_para=14.0, m=5):
    nbs, P, shell_r, fname = S.scms_neighborhoods(sim, n_points=100, nb_radius=60.0,
                                                  h=h, proj=(0, 2), n_seeds=2500)
    rows = []
    for nb in nbs:
        perp0 = S.extract_perp(nb["local"], nb["coord"], nb["theta"], box_perp, box_para)
        if perp0.size < 60:
            continue
        s_th_bs, s_c_bs = sigma_theta(nb, h), sigma_center(perp0, h)
        s_th_an, s_c_an = sigma_theta_analytic(nb, h), sigma_center_analytic(perp0, h)
        tau = box_perp / 30.0                            # one smoothing scale, both sides
        axis = jnp.array([jnp.sin(nb["theta"]), jnp.cos(nb["theta"])])
        gth, gn = mu_geometry_sensitivities(jnp.asarray(nb["coord"]), axis,
                                            jnp.asarray(nb["local"]), box_perp, box_para, m, tau)
        gth, gn = float(gth), float(gn)
        dg_bs = np.hypot(gth * s_th_bs, gn * s_c_bs)      # delta, bootstrap σ inputs
        dg_an = np.hypot(gth * s_th_an, gn * s_c_an)      # delta, analytic σ inputs
        mc = mc_mu_geom(nb, box_perp, box_para, s_th_bs, s_c_bs, m, tau)
        rows.append((s_th_bs, s_th_an, s_c_bs, s_c_an, dg_bs, dg_an, mc))
    rows = np.array(rows)
    print(f"SCMS shell r={shell_r:.0f}: {rows.shape[0]} ridge points")

    def _scatter(ax, xb, ya, title, xl, yl):
        ax.scatter(xb, ya, c="C0", s=40, zorder=3)
        lim = [0, np.nanmax(np.concatenate([xb, ya])) * 1.1 + 1e-9]
        ax.plot(lim, lim, "k--", lw=1, label="y = x")
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_title(title, fontsize=10); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.legend(fontsize=8)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    _scatter(ax[0], rows[:, 6], rows[:, 4],
             "PROPAGATION: delta-method vs Monte-Carlo σ_geom(μ)\n(same bootstrap σ_θ,σ_c inputs)",
             "Monte-Carlo σ_geom (resampling)", "delta-method σ_geom (autodiff)")
    _scatter(ax[1], rows[:, 0], rows[:, 1],
             "σ_θ: analytic (perturbation) vs bootstrap", "bootstrap σ_θ [rad]", "analytic σ_θ [rad]")
    _scatter(ax[2], rows[:, 2], rows[:, 3],
             "σ_center: analytic (mode SE) vs bootstrap", "bootstrap σ_center", "analytic σ_center")
    fig.suptitle(f"Resampling-free geometry error: analytic delta method vs the "
                 f"bootstrap/MC baseline  ({fname})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "unc_geometry_analytic.png")


# --------------------------------------------------------------------------
# figure 4: what the bootstrap/MC actually sees at ONE ridge point — the mu
# decomposition, the counting-sigma distribution, and the geometry-sigma
# distribution, each overlaid with the analytic value.
# --------------------------------------------------------------------------
def _mu_terms_np(perp, box_perp, m=5):
    rebase = perp * (2.0 * np.pi / box_perp)
    j = np.arange(1, m + 1)[:, None]
    a = np.cos(j * rebase[None, :]).sum(1)
    b = np.sin(j * rebase[None, :]).sum(1)
    return np.abs(a), np.abs(b)


def fig_mu_decomp(sim, h=5.0, box_perp=24.0, box_para=12.0, m=5,
                  shell_r=194.0, target=(-34.0, 150.0)):
    from scuds2.scms import ridge_quality
    from scipy.spatial import cKDTree
    res, P, shell_r, fname = S.run_scms(sim, shell_r=shell_r, proj=(0, 2),
                                        dr=30.0, h=h, n_seeds=2500)
    coords = np.asarray(res.coords)
    q = ridge_quality(res)
    good = np.where(np.asarray(res.converged) & (q > 0.4))[0]
    gi = good[np.argmin(np.sum((coords[good] - np.array(target)) ** 2, axis=1))]
    c = coords[gi]
    evec = np.asarray(res.eigvecs)[gi, :, 0]
    theta = float(np.arctan2(evec[0], evec[1]))
    local = P[cKDTree(P).query_ball_point(c, 40.0)]
    nb = {"coord": c, "theta": theta, "quality": float(q[gi]), "local": local}
    print(f"target {target} -> nearest ridge ({c[0]:.0f},{c[1]:.0f}), "
          f"dist={np.hypot(*(c - np.array(target))):.1f}, q={nb['quality']:.2f}, "
          f"n_box≈(see fig), n_good={good.size}")
    axis = jnp.array([jnp.sin(theta), jnp.cos(theta)])
    perp0 = S.extract_perp(local, c, theta, box_perp, box_para)

    # analytic value + the two analytic sigmas
    mu0, sig_count = mu_sigma_box(jnp.asarray(c), axis, jnp.asarray(local), box_perp, box_para, m)
    mu0, sig_count = float(mu0), float(sig_count)
    s_th, s_c = sigma_theta_analytic(nb, h), sigma_center_analytic(perp0, h)
    tau = box_perp / 30.0
    gth, gn = mu_geometry_sensitivities(jnp.asarray(c), axis, jnp.asarray(local),
                                        box_perp, box_para, m, tau)
    sig_geom = float(np.hypot(float(gth) * s_th, float(gn) * s_c))

    # counting bootstrap: resample the box points
    B, n = 600, perp0.size
    mu_boot, Aamp, Bamp = [], [], []
    for _ in range(B):
        a, b = _mu_terms_np(perp0[RNG.integers(0, n, n)], box_perp, m)
        Aamp.append(a); Bamp.append(b); mu_boot.append(b.sum() / (a.sum() + b.sum()))
    mu_boot, Aamp, Bamp = np.array(mu_boot), np.array(Aamp), np.array(Bamp)

    # geometry MC: perturb angle + center, recompute the soft-mask mu
    K = 600
    nrm = np.array([np.sin(theta), np.cos(theta)])
    ths = theta + RNG.normal(0, s_th, K)
    cs = c[None, :] + RNG.normal(0, s_c, K)[:, None] * nrm[None, :]
    f = jax.vmap(lambda t, cc: _mu_smooth(t, cc, jnp.asarray(local), box_perp, box_para, m, tau))
    mu_mc = np.asarray(f(jnp.asarray(ths), jnp.asarray(cs)))

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    # panel 1: mu decomposition (sym vs asym amplitudes), with bootstrap spread
    j = np.arange(1, m + 1)
    a0, b0 = _mu_terms_np(perp0, box_perp, m)
    ax[0].bar(j - 0.19, a0, 0.38, yerr=Aamp.std(0), capsize=3, color="C0", label="|a_j|  (cos, symmetric)")
    ax[0].bar(j + 0.19, b0, 0.38, yerr=Bamp.std(0), capsize=3, color="C3", label="|b_j|  (sin, asymmetric)")
    ax[0].set_xlabel("orthogonal-series term j"); ax[0].set_ylabel("amplitude")
    ax[0].set_title(f"μ decomposition  (ridge q={nb['quality']:.2f}, n={n})\n"
                    f"μ = Σ|b| / Σ(|a|+|b|) = {mu0:.3f}  (err bars = bootstrap)", fontsize=10)
    ax[0].legend(fontsize=8)

    # panel 2: counting-noise sigma — bootstrap distribution vs analytic
    ax[1].hist(mu_boot, bins=40, color="0.75", density=True)
    ax[1].axvline(mu0, color="k", lw=1.5)
    ax[1].axvspan(mu0 - sig_count, mu0 + sig_count, color="C2", alpha=0.3,
                  label=f"analytic σ_count = {sig_count:.3f}")
    ax[1].set_xlabel("μ over point-resamples")
    ax[1].set_title(f"Counting noise\nbootstrap σ = {mu_boot.std():.3f}  vs  analytic {sig_count:.3f}", fontsize=10)
    ax[1].legend(fontsize=8)

    # panel 3: geometry sigma — MC distribution vs analytic delta
    ax[2].hist(mu_mc, bins=40, color="0.75", density=True)
    ax[2].axvline(mu0, color="k", lw=1.5)
    ax[2].axvspan(mu0 - sig_geom, mu0 + sig_geom, color="C1", alpha=0.3,
                  label=f"analytic σ_geom (delta) = {sig_geom:.3f}")
    ax[2].set_xlabel("μ over (angle, center) perturbations")
    ax[2].set_title(f"Geometry error\nMC σ = {np.nanstd(mu_mc):.3f}  vs  analytic delta {sig_geom:.3f}", fontsize=10)
    ax[2].legend(fontsize=8)

    fig.suptitle(f"One ridge point: what bootstrap/MC sees vs the analytic σ  "
                 f"(shell r={shell_r:.0f}, {fname})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "unc_mu_decomp.png")


def fig_projections(sim, h=15.0):
    """Debris in all three Cartesian projections + N(r), with the current (x,z)
    SCMS ridge overlaid — to choose a projection/region that actually shows a
    shell edge."""
    from scuds2.scms import ridge_quality
    pos, mass, fname = S.load_debris(sim)
    r3 = np.linalg.norm(pos, axis=1)
    rs, _, _ = S.find_caustics(r3)
    rclip = 1.3 * (max(rs) if rs else np.percentile(r3, 95))
    inner = pos[r3 < rclip]

    res, _, shell_r, _ = S.run_scms(sim, h=h, proj=(0, 2))
    ridge = np.asarray(res.coords)
    good = np.asarray(res.converged) & (ridge_quality(res) > 0.5)

    fig, ax = plt.subplots(2, 2, figsize=(13, 12))
    panels = [((0, 1), "x", "y", ax[0, 0]), ((0, 2), "x", "z", ax[0, 1]),
              ((1, 2), "y", "z", ax[1, 0])]
    for (i, jx), la, lb, a in panels:
        lim = np.percentile(np.abs(np.c_[inner[:, i], inner[:, jx]]), 99.5)
        a.hexbin(inner[:, i], inner[:, jx], gridsize=240, bins="log", cmap="magma",
                 extent=(-lim, lim, -lim, lim))
        a.set_aspect("equal"); a.set_xlabel(la); a.set_ylabel(lb)
        a.set_title(f"{la}-{lb} projection")
    ax[0, 1].scatter(ridge[good, 0], ridge[good, 1], s=5, c="cyan", alpha=0.7,
                     label=f"SCMS ridge (x-z, r={shell_r:.0f} cap)")
    ax[0, 1].legend(fontsize=8, loc="upper right")

    aR = ax[1, 1]
    hh, edges = np.histogram(r3, bins=500, range=(0, rclip * 1.05))
    cen = 0.5 * (edges[1:] + edges[:-1])
    aR.step(cen, hh, where="mid", lw=0.8)
    for rc in rs:
        aR.axvline(rc, color="C3", lw=0.9, ls=":")
    aR.set_title(f"3-D radial N(r); shells at r ≈ {np.round(sorted(rs)).astype(int).tolist()}")
    aR.set_xlabel("r (3-D)"); aR.set_ylabel("counts")
    fig.suptitle(f"Debris projections + SCMS ridge  ({fname}) — pick a projection/region "
                 "with a real edge", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "unc_projections.png")


def fig_box_view(sim, h=5.0, box_perp=24.0, box_para=12.0, shell_r=150.0,
                 target=None, m=5):
    """Show the data, the ridge arc, and the box at a ridge point, next to the
    across-ridge cross-section + orthogonal-series decomposition. If ``target``
    is None, pick the *most asymmetric* (highest-μ) ridge point on the shell."""
    from scuds2.scms import ridge_quality
    res, P, sr, fname = S.run_scms(sim, shell_r=shell_r, proj=(0, 2), dr=30.0,
                                   h=h, n_seeds=2500)
    coords = np.asarray(res.coords); q = ridge_quality(res)
    good = np.where(np.asarray(res.converged) & (q > 0.4))[0]
    axes_g = np.asarray(res.eigvecs)[good, :, 0]
    if target is None:
        cg = coords[good]
        mus = []
        for i in range(0, len(good), 256):
            mm = jax.vmap(lambda x, a: mu_sigma_box(x, a, jnp.asarray(P),
                          box_perp, box_para, m)[0])(
                jnp.asarray(cg[i:i + 256]), jnp.asarray(axes_g[i:i + 256]))
            mus.append(np.asarray(mm))
        mus = np.concatenate(mus)
        sel = int(np.nanargmax(mus)); gi = good[sel]
        print(f"shell r={sr:.0f}: most-asymmetric ridge μ={mus[sel]:.3f} at "
              f"({coords[gi,0]:.0f},{coords[gi,1]:.0f}); μ range [{np.nanmin(mus):.2f},{np.nanmax(mus):.2f}]")
    else:
        gi = good[np.argmin(np.sum((coords[good] - np.array(target)) ** 2, axis=1))]
    c = coords[gi]
    evec = np.asarray(res.eigvecs)[gi, :, 0]
    theta = float(np.arctan2(evec[0], evec[1]))
    ct, st = np.cos(theta), np.sin(theta)
    rot = np.array([[ct, -st], [st, ct]])
    nrm = np.array([st, ct])

    rd = (P - c) @ rot.T
    along, perp = rd[:, 0], rd[:, 1]
    inbox = (np.abs(along) < box_para / 2) & (np.abs(perp) < box_perp / 2)
    W = 36.0
    near = np.max(np.abs(P - c), axis=1) < W
    rg = coords[good]; nearr = np.max(np.abs(rg - c), axis=1) < W

    fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
    ax[0].scatter(P[near & ~inbox, 0], P[near & ~inbox, 1], s=8, c="0.7", alpha=0.5)
    ax[0].scatter(P[inbox, 0], P[inbox, 1], s=10, c="C0", alpha=0.7, label="in box")
    ax[0].scatter(rg[nearr, 0], rg[nearr, 1], s=12, c="magenta", alpha=0.8, label="ridge")
    ax[0].scatter([c[0]], [c[1]], c="k", s=100, zorder=7, label="this ridge pt")
    ax[0].annotate("", xy=(c[0] + 14 * nrm[0], c[1] + 14 * nrm[1]), xytext=(c[0], c[1]),
                   arrowprops=dict(arrowstyle="->", color="k", lw=2.0), zorder=7)
    rf = np.array([[-box_para / 2, -box_perp / 2], [box_para / 2, -box_perp / 2],
                   [box_para / 2, box_perp / 2], [-box_para / 2, box_perp / 2],
                   [-box_para / 2, -box_perp / 2]])
    box = c + rf @ rot
    ax[0].plot(box[:, 0], box[:, 1], "r", lw=2.4, label=f"box {box_para:.0f}×{box_perp:.0f}")
    ax[0].set_xlim(c[0] - W, c[0] + W); ax[0].set_ylim(c[1] - W, c[1] + W)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x"); ax[0].set_ylabel("z")
    ax[0].set_title(f"ridge ({c[0]:.0f},{c[1]:.0f}) q={q[gi]:.2f}; arrow = normal; "
                    "magenta = ridge arc", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper right")

    pb = perp[inbox]
    grid = np.linspace(-box_perp / 2, box_perp / 2, 300)
    # bootstrap error-band sampling (low alpha) of the reconstruction + asym part
    for _ in range(60):
        bs = pb[RNG.integers(0, pb.size, pb.size)]
        pf_b, _, pa_b = _recon(grid, bs, box_perp)
        ax[1].plot(grid, pf_b, color="C2", alpha=0.05, lw=1)
        ax[1].plot(grid, pa_b, color="C3", alpha=0.05, lw=1)
    pf, ps, pa = _recon(grid, pb, box_perp)
    ax[1].hist(pb, bins=30, density=True, color="0.82", label="data")
    ax[1].plot(grid, pf, color="C2", lw=2.2, label="reconstruction $\\hat f$")
    ax[1].plot(grid, ps, color="C0", lw=2.0, label="symmetric (cos)")
    ax[1].plot(grid, pa, color="C3", lw=2.0, label="asymmetric (sin)")
    ax[1].axhline(0, color="k", lw=0.6); ax[1].axvline(0, color="k", lw=0.6, ls=":")
    ax[1].set_xlabel("across-ridge coord (perp)"); ax[1].set_ylabel("density")
    ax[1].set_title(f"orthogonal-series decomposition  (n={pb.size}, μ={_mu_box_np(pb, box_perp):.3f})\n"
                    "faint = bootstrap error band", fontsize=10)
    ax[1].legend(fontsize=8)
    fig.suptitle(f"Box + ridge at the selected point  (shell r={sr:.0f}, h={h:g}, {fname})",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "unc_box_view.png")


def _mu_box_np(perp, box_perp, m=5):
    rebase = perp * (2.0 * np.pi / box_perp)
    j = np.arange(1, m + 1)[:, None]
    a = np.cos(j * rebase[None, :]).sum(1)
    b = np.sin(j * rebase[None, :]).sum(1)
    Ss, Sa = np.abs(a).sum(), np.abs(b).sum()
    return Sa / (Ss + Sa) if (Ss + Sa) > 0 else np.nan


def _recon(grid, perp_data, box_perp, m=5):
    """Orthogonal-series density estimate (Hendel 2019 Eq. 5) on `grid`, split
    into symmetric (cosine) and asymmetric (sine) parts. All are densities over
    perp (integrate to 1 / 0). Returns (full, symmetric, asymmetric)."""
    x = perp_data * (2.0 * np.pi / box_perp)
    j = np.arange(1, m + 1)[:, None]
    cj = np.cos(j * x[None, :]).mean(1)               # (1/n)Σcos(jx) -> density coeffs
    sj = np.sin(j * x[None, :]).mean(1)
    xg = grid * (2.0 * np.pi / box_perp)
    cos_t = 2.0 * np.sum(cj[:, None] * np.cos(j * xg[None, :]), axis=0)
    sin_t = 2.0 * np.sum(sj[:, None] * np.sin(j * xg[None, :]), axis=0)
    p_sym = (1.0 + cos_t) / box_perp
    p_asym = sin_t / box_perp
    return p_sym + p_asym, p_sym, p_asym


def _box_decomp_fig(P, coords_good, c, theta, box_perp, box_para, m, suptitle, outname,
                    labels=("x", "y")):
    """2-panel figure: the box+ridge in configuration space, and the across-ridge
    orthogonal-series decomposition (data, reconstruction, sym/asym) with a
    bootstrap error band."""
    ct, st = np.cos(theta), np.sin(theta)
    rot = np.array([[ct, -st], [st, ct]]); nrm = np.array([st, ct])
    rd = (P - c) @ rot.T
    along, perp = rd[:, 0], rd[:, 1]
    inbox = (np.abs(along) < box_para / 2) & (np.abs(perp) < box_perp / 2)
    W = max(box_perp, box_para) * 1.8
    near = np.max(np.abs(P - c), axis=1) < W
    nearr = np.max(np.abs(coords_good - c), axis=1) < W

    fig, ax = plt.subplots(1, 2, figsize=(14, 6.3))
    # log-density hexbin so the edge gradient is visible (scatter saturates to grey)
    ax[0].hexbin(P[near, 0], P[near, 1], gridsize=70, bins="log", cmap="Greys",
                 extent=(c[0] - W, c[0] + W, c[1] - W, c[1] + W))
    ax[0].scatter(coords_good[nearr, 0], coords_good[nearr, 1], s=16, c="C0",
                  alpha=0.85, label="ridge", zorder=5)
    ax[0].scatter([c[0]], [c[1]], c="cyan", s=110, edgecolor="k", zorder=7, label="this pt")
    ax[0].annotate("", xy=(c[0] + 0.4 * W * nrm[0], c[1] + 0.4 * W * nrm[1]),
                   xytext=(c[0], c[1]), arrowprops=dict(arrowstyle="->", color="cyan", lw=2.2), zorder=7)
    rf = np.array([[-box_para / 2, -box_perp / 2], [box_para / 2, -box_perp / 2],
                   [box_para / 2, box_perp / 2], [-box_para / 2, box_perp / 2],
                   [-box_para / 2, -box_perp / 2]])
    box = c + rf @ rot
    ax[0].plot(box[:, 0], box[:, 1], "r", lw=2.4, label=f"box {box_para:.0f}×{box_perp:.0f}")
    ax[0].set_xlim(c[0] - W, c[0] + W); ax[0].set_ylim(c[1] - W, c[1] + W)
    ax[0].set_aspect("equal"); ax[0].set_xlabel(labels[0]); ax[0].set_ylabel(labels[1])
    ax[0].set_title(f"box + ridge at ({c[0]:.0f},{c[1]:.0f}); arrow = normal", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper right")

    pb = perp[inbox]
    grid = np.linspace(-box_perp / 2, box_perp / 2, 300)
    for _ in range(60):
        bs = pb[RNG.integers(0, pb.size, pb.size)]
        pf_b, _, pa_b = _recon(grid, bs, box_perp)
        ax[1].plot(grid, pf_b, color="C2", alpha=0.05, lw=1)
        ax[1].plot(grid, pa_b, color="C3", alpha=0.05, lw=1)
    pf, ps, pa = _recon(grid, pb, box_perp)
    ax[1].hist(pb, bins=30, density=True, color="0.82", label="data")
    ax[1].plot(grid, pf, "C2", lw=2.2, label="reconstruction $\\hat f$")
    ax[1].plot(grid, ps, "C0", lw=2.0, label="symmetric (cos)")
    ax[1].plot(grid, pa, "C3", lw=2.0, label="asymmetric (sin)")
    ax[1].axhline(0, color="k", lw=0.6); ax[1].axvline(0, color="k", lw=0.6, ls=":")
    ax[1].set_xlabel("across-ridge coord (perp)"); ax[1].set_ylabel("density")
    ax[1].set_title(f"orthogonal-series decomposition  (n={pb.size}, "
                    f"μ={_mu_box_np(pb, box_perp):.3f}); faint = bootstrap", fontsize=10)
    ax[1].legend(fontsize=8)
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, outname)


def fig_bandwidth(sim, shell_r=194.0, proj=(0, 2), dr=30.0, hs=(3.0, 5.0, 8.0, 15.0)):
    """Where does the SCMS ridge land vs the caustic edge, as a function of
    bandwidth h, on one shell? Pick the h that hugs the edge without going noisy."""
    from scuds2.scms import ridge_quality
    la, lb = "xyz"[proj[0]], "xyz"[proj[1]]
    fig, ax = plt.subplots(2, 2, figsize=(13, 12))
    for hv, a in zip(hs, ax.ravel()):
        res, P, sr, fname = S.run_scms(sim, shell_r=shell_r, proj=proj, dr=dr, h=hv)
        ridge = np.asarray(res.coords)
        q = ridge_quality(res); conv = np.asarray(res.converged)
        good = conv & (q > 0.4)
        a.hexbin(P[:, 0], P[:, 1], gridsize=220, bins="log", cmap="Greys")
        a.scatter(ridge[good, 0], ridge[good, 1], s=6, c="red", alpha=0.6, zorder=4)
        a.set_aspect("equal"); a.set_xlabel(la); a.set_ylabel(lb)
        a.set_title(f"h={hv:g}:  conv={conv.mean():.2f}, q_med={np.median(q):.2f}, "
                    f"n_ridge={int(good.sum())}", fontsize=10)
    fig.suptitle(f"SCMS ridge vs caustic edge across bandwidth h  "
                 f"(shell r≈{shell_r:.0f}, {la}-{lb})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "unc_bandwidth.png")


def _mu_sigma_local(local, c, theta, box_perp, box_para, m=5):
    """Numpy μ + analytic σ(μ) from a *local* point set (KD-tree neighborhood):
    rotate into the ridge frame, box-mask, orthogonal-series μ + coefficient-
    covariance σ. Matches morphology.mu_sigma_box; O(box), no O(N)."""
    dx = local[:, 0] - c[0]; dy = local[:, 1] - c[1]
    ct, st = np.cos(theta), np.sin(theta)
    along = dx * ct - dy * st
    perp = dx * st + dy * ct
    inbox = (np.abs(along) < box_para / 2) & (np.abs(perp) < box_perp / 2)
    pb = perp[inbox]; n = pb.size
    if n <= m:
        return np.nan, np.nan, n
    x = pb * (2.0 * np.pi / box_perp)
    j = np.arange(1, m + 1)[:, None]
    cos = np.cos(j * x[None, :]); sin = np.sin(j * x[None, :])      # (m, n)
    a = cos.sum(1); b = sin.sum(1)
    Ssym, Sasy = np.abs(a).sum(), np.abs(b).sum(); Stot = Ssym + Sasy
    if Stot == 0:
        return np.nan, np.nan, n
    C = np.vstack([cos, sin])                                       # (2m, n)
    cov = C @ C.T - np.outer(C.sum(1), C.sum(1)) / n
    g = np.concatenate([-np.sign(a) * Sasy / Stot ** 2, np.sign(b) * Ssym / Stot ** 2])
    return float(Sasy / Stot), float(np.sqrt(max(g @ cov @ g, 0.0))), n


def fig_ridge_map(sim=None, proj=(0, 1), h=11.0, box_perp_h=4.0, box_para_h=2.0, m=5,
                  n_scms=120000, n_seeds=5000, seed_density_percentile=None,
                  ridge_density_percentile=None, q_min=0.0, r_min=50.0):
    # H19 recipe (see docs/asymmetry_morphology.md "the real lever"): h ~ R_shell/15
    # (NOT small h, which fragments into noise), 4h x 2h box, and ONLY a central mask
    # -- no quality/density-percentile cut, which otherwise guts coverage.
    box_perp, box_para = box_perp_h * h, box_para_h * h
    """Config-space ridge map on a *planar* (in-projection) shell system: run SCMS
    on the projected debris (no radial slab, density-cut seeds), colour the ridge
    points by quality, asymmetry μ, and significance μ/σ(μ), then drill into the
    most-significant point with the box + decomposition."""
    from scuds2 import StreamRidge
    from scuds2.scms import ridge_quality
    from scipy.spatial import cKDTree
    snap = sim or SNAP121
    pos, mass, fname = S.load_debris(snap)
    P = np.ascontiguousarray(pos[:, list(proj)])          # FULL debris (no subsample)
    rng = np.random.default_rng(0)

    # SCMS ridge *location* on a subsample (robust); morphology uses full data below
    si = rng.choice(P.shape[0], min(n_scms, P.shape[0]), replace=False)
    Ps, Ws = P[si], mass[si]
    sr = StreamRidge(pos=Ps, mass=Ws, h=h, d=1)
    sd = rng.choice(Ps.shape[0], min(n_seeds, Ps.shape[0]), replace=False)
    res = sr.fit(seeds=Ps[sd], tol=1e-4, max_iter=400,
                 seed_density_percentile=seed_density_percentile)
    coords = np.asarray(res.coords)
    q = ridge_quality(res)
    conv = np.asarray(res.converged)
    normals = np.asarray(res.eigvecs)[:, :, 0]

    # keep ridge points that are clean AND landed on real (dense-enough) structure
    # -- seeds are sown everywhere; we filter the *output* by density, not the seeds
    logp = np.asarray(res.log_density)
    Rc = np.hypot(coords[:, 0], coords[:, 1])
    base = conv & (q > q_min) & (Rc > r_min)          # exclude the pericenter core
    if ridge_density_percentile is not None:          # optional; H19 used no density cut
        base = base & (logp >= np.percentile(logp[base], ridge_density_percentile))
    good0 = np.where(base)[0]

    # μ + σ over the FULL data via KD-tree neighborhoods (dense boxes, O(box))
    tree = cKDTree(P)
    rad = np.hypot(box_para / 2, box_perp / 2) + 1.0
    nbrs = tree.query_ball_point(coords[good0], rad, workers=-1)
    mu = np.full(coords.shape[0], np.nan); sig = np.full_like(mu, np.nan)
    nbox = np.zeros(coords.shape[0], int)
    for k, idxs in zip(good0, nbrs):
        th = float(np.arctan2(normals[k, 0], normals[k, 1]))
        mu[k], sig[k], nbox[k] = _mu_sigma_local(P[idxs], coords[k], th, box_perp, box_para, m)
    signif = mu / np.where(sig > 0, sig, np.nan)
    good = base & (logp >= dthresh) & np.isfinite(mu) & np.isfinite(signif)
    print(f"{fname}: {good.sum()} good ridge pts (full-data boxes, median n_box="
          f"{int(np.median(nbox[good]))}); μ max={np.nanmax(mu[good]):.2f}, "
          f"signif max={np.nanmax(signif[good]):.1f}")

    la, lb = "xyz"[proj[0]], "xyz"[proj[1]]
    lim = np.percentile(np.abs(P), 99.0)
    fig, ax = plt.subplots(1, 3, figsize=(15.6, 5.6))
    fields = [("ridge quality q", q, 0.0, 1.0, "viridis"),
              ("asymmetry μ", mu, 0.0, 0.6, "magma"),
              ("significance μ/σ(μ)", signif, 0.0, np.nanpercentile(signif[good], 97), "magma")]
    for (title, val, vmin, vmax, cmap), a in zip(fields, ax):
        a.hexbin(P[:, 0], P[:, 1], gridsize=240, bins="log", cmap="Greys",
                 extent=(-lim, lim, -lim, lim))
        sc = a.scatter(coords[good, 0], coords[good, 1], c=val[good], s=8,
                       cmap=cmap, vmin=vmin, vmax=vmax)
        plt.colorbar(sc, ax=a, fraction=0.046, pad=0.02)
        a.set_aspect("equal"); a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        a.set_xlabel(la); a.set_ylabel(lb); a.set_title(title, fontsize=10)
    fig.suptitle(f"Ridge map  ({fname}, {la}-{lb}, h={h:g}): quality / asymmetry / significance",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "unc_ridge_map.png")

    # drill into a real EDGE: highest μ among significant, clean, *outer* points
    # (max-significance alone just picks the dense centre).
    R = np.hypot(coords[:, 0], coords[:, 1])
    edge = good & (signif > 3.0) & (q > 0.6) & (R > 60.0)
    if not edge.any():
        edge = good
    ms = np.where(edge)[0][int(np.nanargmax(mu[edge]))]
    c = coords[ms]; theta = float(np.arctan2(normals[ms, 0], normals[ms, 1]))
    print(f"edge pick: μ={mu[ms]:.3f}, μ/σ={signif[ms]:.1f}, q={q[ms]:.2f}, "
          f"n_box={nbox[ms]} at ({c[0]:.0f},{c[1]:.0f}), R={R[ms]:.0f}")
    _box_decomp_fig(P, coords[good], c, theta, box_perp, box_para, m,
                    suptitle=f"Outer shell-edge pick: μ={mu[ms]:.2f}, μ/σ={signif[ms]:.1f}, "
                             f"q={q[ms]:.2f}, n={nbox[ms]}  ({fname}, {la}-{lb})",
                    outname="unc_map_decomp.png", labels=(la, lb))


def fig_h_sweep(sim=None, proj=(0, 1), hs=(2.0, 3.0, 4.0, 6.0), m=5, n_scms=50000,
                n_seeds=2500, ridge_density_percentile=30.0, q_min=0.5, r_min=50.0):
    """Small-bandwidth sweep on the planar sim: does sharpening h (toward the 2019
    effective resolution) trace the shells better / raise μ? Ridge points colored
    by μ, box tied to h (6h×3h)."""
    from scuds2 import StreamRidge
    from scuds2.scms import ridge_quality
    from scipy.spatial import cKDTree
    snap = sim or SNAP121
    pos, mass, fname = S.load_debris(snap)
    P = np.ascontiguousarray(pos[:, list(proj)])
    rng = np.random.default_rng(0)
    si = rng.choice(P.shape[0], min(n_scms, P.shape[0]), replace=False)
    Ps, Ws = P[si], mass[si]
    sd = rng.choice(Ps.shape[0], min(n_seeds, Ps.shape[0]), replace=False)
    tree = cKDTree(P)
    lim = np.percentile(np.abs(P), 99.0)
    la, lb = "xyz"[proj[0]], "xyz"[proj[1]]

    fig, ax = plt.subplots(2, 2, figsize=(13, 12))
    for hv, a in zip(hs, ax.ravel()):
        box_perp, box_para = 6.0 * hv, 3.0 * hv
        sr = StreamRidge(pos=Ps, mass=Ws, h=hv, d=1)
        res = sr.fit(seeds=Ps[sd], tol=1e-4, max_iter=400)
        coords = np.asarray(res.coords); q = ridge_quality(res)
        conv = np.asarray(res.converged); normals = np.asarray(res.eigvecs)[:, :, 0]
        logp = np.asarray(res.log_density); Rc = np.hypot(coords[:, 0], coords[:, 1])
        base = conv & (q > q_min) & (Rc > r_min)
        dthresh = np.percentile(logp[base], ridge_density_percentile)
        good0 = np.where(base & (logp >= dthresh))[0]
        rad = np.hypot(box_para / 2, box_perp / 2) + 1.0
        nbrs = tree.query_ball_point(coords[good0], rad, workers=-1)
        mu = np.full(coords.shape[0], np.nan)
        for k, ix in zip(good0, nbrs):
            th = float(np.arctan2(normals[k, 0], normals[k, 1]))
            mu[k], _, _ = _mu_sigma_local(P[ix], coords[k], th, box_perp, box_para, m)
        good = base & (logp >= dthresh) & np.isfinite(mu)
        print(f"h={hv:g}: {good.sum()} pts, μ median={np.nanmedian(mu[good]):.3f}, "
              f"p90={np.nanpercentile(mu[good], 90):.3f}, max={np.nanmax(mu[good]):.2f}")
        a.hexbin(P[:, 0], P[:, 1], gridsize=240, bins="log", cmap="Greys",
                 extent=(-lim, lim, -lim, lim))
        sc = a.scatter(coords[good, 0], coords[good, 1], c=mu[good], s=7, cmap="magma",
                       vmin=0, vmax=0.6)
        plt.colorbar(sc, ax=a, fraction=0.046, pad=0.02)
        a.set_aspect("equal"); a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        a.set_title(f"h={hv:g}: {good.sum()} pts, median μ={np.nanmedian(mu[good]):.2f}, "
                    f"p90={np.nanpercentile(mu[good],90):.2f}", fontsize=9)
    fig.suptitle(f"Bandwidth sweep (planar {fname}, {la}-{lb}): ridge μ vs h", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "unc_h_sweep.png")


def fig_h19_faithful(sim=None, proj=(0, 1), n_scms=100000, n_seeds=5000,
                     h_small=3.0, h_match=11.0, m=5, r_min=50.0):
    """Reproduce the H19 recipe and compare to the (bad) sweep recipe.

    H19 (Fig. 4): 5000 random-data seeds on the *full*-data Gaussian KDE, box
    4h(perp)x2h(para), h/R ~ 0.06 (h=2 kpc, shells at R~30), and the ONLY filter
    is a central mask (r<15 kpc). No quality / density-percentile cut.

    Three panels at fixed seeds/data isolate the two knobs:
      A  h=h_small, central-mask only   -> small h fragments even unfiltered
      B  h=h_match (~R/15), central-mask -> the H19-faithful trace
      C  h=h_match, hard filter (q>0.5 & density>30th pct) -> filtering eats coverage
    μ is measured on the FULL particle data in each box (cKDTree), as in H19.
    """
    from scuds2 import StreamRidge
    from scuds2.scms import ridge_quality
    from scipy.spatial import cKDTree
    snap = sim or SNAP121
    pos, mass, fname = S.load_debris(snap)
    P = np.ascontiguousarray(pos[:, list(proj)])
    rng = np.random.default_rng(0)
    si = rng.choice(P.shape[0], min(n_scms, P.shape[0]), replace=False)
    Ps, Ws = P[si], mass[si]
    sd = rng.choice(Ps.shape[0], min(n_seeds, Ps.shape[0]), replace=False)
    tree = cKDTree(P)
    lim = np.percentile(np.abs(P), 99.0)
    la, lb = "xyz"[proj[0]], "xyz"[proj[1]]

    def fit(hv):
        sr = StreamRidge(pos=Ps, mass=Ws, h=hv, d=1)
        return sr.fit(seeds=Ps[sd], tol=1e-4, max_iter=400)

    def measure(res, hv, hard):
        coords = np.asarray(res.coords); q = ridge_quality(res)
        conv = np.asarray(res.converged); normals = np.asarray(res.eigvecs)[:, :, 0]
        logp = np.asarray(res.log_density); Rc = np.hypot(coords[:, 0], coords[:, 1])
        base = conv & (Rc > r_min)                       # H19 central mask
        if hard:
            base &= (q > 0.5)
            base &= logp >= np.percentile(logp[base], 30.0)
        box_perp, box_para = 4.0 * hv, 2.0 * hv          # H19 box: 4h perp, 2h para
        good0 = np.where(base)[0]
        rad = np.hypot(box_para / 2, box_perp / 2) + 1.0
        nbrs = tree.query_ball_point(coords[good0], rad, workers=-1)
        mu = np.full(coords.shape[0], np.nan)
        for k, ix in zip(good0, nbrs):
            th = float(np.arctan2(normals[k, 0], normals[k, 1]))
            mu[k], _, _ = _mu_sigma_local(P[ix], coords[k], th, box_perp, box_para, m)
        good = base & np.isfinite(mu)
        return coords, mu, good

    res_s, res_m = fit(h_small), fit(h_match)
    panels = [(f"A: h={h_small:g}, central-mask only", res_s, h_small, False),
              (f"B: h={h_match:g} (H19-faithful)", res_m, h_match, False),
              (f"C: h={h_match:g}, hard filter (q>0.5, dens>p30)", res_m, h_match, True)]

    fig, ax = plt.subplots(1, 3, figsize=(18, 6.4))
    for (title, res, hv, hard), a in zip(panels, ax):
        coords, mu, good = measure(res, hv, hard)
        print(f"{title}: {good.sum()} pts, median μ={np.nanmedian(mu[good]):.3f}, "
              f"p90={np.nanpercentile(mu[good], 90):.3f}")
        a.hexbin(P[:, 0], P[:, 1], gridsize=240, bins="log", cmap="Greys",
                 extent=(-lim, lim, -lim, lim))
        sc = a.scatter(coords[good, 0], coords[good, 1], c=mu[good], s=6, cmap="magma",
                       vmin=0, vmax=0.6)
        plt.colorbar(sc, ax=a, fraction=0.046, pad=0.02)
        a.set_aspect("equal"); a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        a.set_title(f"{title}\n{good.sum()} pts, median μ={np.nanmedian(mu[good]):.2f}",
                    fontsize=9)
    fig.suptitle(f"H19-faithful vs sweep recipe ({fname}, {la}-{lb}, {n_scms//1000}k data, "
                 f"{n_seeds} seeds)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "unc_h19_faithful.png")


def _kde2d(gxy, data, kernel, hh, chunk=800):
    """2-D KDE density at grid points gxy (G,2) from data (n,2), kernel/bandwidth hh.
    Integrates to ~1 after the per-map renormalization done by the caller."""
    out = np.empty(gxy.shape[0])
    for i in range(0, gxy.shape[0], chunk):
        d2 = np.sum((gxy[i:i + chunk, None, :] - data[None, :, :]) ** 2, axis=2) / hh ** 2
        if kernel == "gaussian":
            K = np.exp(-d2 / 2.0)
        elif kernel == "biweight":
            K = np.where(d2 < 1.0, (1.0 - d2) ** 2, 0.0)
        else:  # tophat / uniform
            K = (d2 < 1.0).astype(float)
        out[i:i + chunk] = K.sum(1)
    return out


def fig_kernel_density(sim=None, proj=(0, 1), sigma=6.0, box_perp=60.0, box_para=30.0,
                       m=5, n_scms=50000, n_seeds=1500, r_min=50.0):
    """Render the KDE *density field* at a real shell edge with Gaussian, compact
    biweight, and tophat kernels at MATCHED smoothing (same std): h_g=σ,
    h_biweight=√7 σ, h_tophat=√3 σ. Top: 2-D maps; bottom: 1-D cut across the edge."""
    from scuds2 import StreamRidge
    from scuds2.scms import ridge_quality
    from scipy.spatial import cKDTree
    import matplotlib.gridspec as gridspec
    snap = sim or SNAP121
    pos, mass, fname = S.load_debris(snap)
    P = np.ascontiguousarray(pos[:, list(proj)])
    rng = np.random.default_rng(0)
    si = rng.choice(P.shape[0], min(n_scms, P.shape[0]), replace=False)
    sr = StreamRidge(pos=P[si], mass=mass[si], h=10.0, d=1)
    sd = rng.choice(si.size, min(n_seeds, si.size), replace=False)
    res = sr.fit(seeds=P[si][sd], tol=1e-4, max_iter=400)
    coords = np.asarray(res.coords); q = ridge_quality(res)
    conv = np.asarray(res.converged); normals = np.asarray(res.eigvecs)[:, :, 0]
    Rc = np.hypot(coords[:, 0], coords[:, 1])
    good = np.where(conv & (q > 0.6) & (Rc > r_min))[0]
    tree = cKDTree(P)
    rad = np.hypot(box_para / 2, box_perp / 2) + 1.0
    nb = tree.query_ball_point(coords[good], rad, workers=-1)
    mus = np.array([_mu_sigma_local(P[ix], coords[g],
                    float(np.arctan2(normals[g, 0], normals[g, 1])),
                    box_perp, box_para, m)[0] for g, ix in zip(good, nb)])
    g = good[int(np.nanargmax(mus))]
    c = coords[g]; theta = float(np.arctan2(normals[g, 0], normals[g, 1]))
    ct, st = np.cos(theta), np.sin(theta); nrm = np.array([st, ct])
    print(f"shell edge at ({c[0]:.0f},{c[1]:.0f}), μ={np.nanmax(mus):.2f}")

    bw = {"gaussian": sigma, "biweight": np.sqrt(7) * sigma, "tophat": np.sqrt(3) * sigma}
    W = box_perp * 0.75
    loc = P[np.max(np.abs(P - c), axis=1) < W + max(bw.values())]

    gx = np.linspace(c[0] - W, c[0] + W, 90); gy = np.linspace(c[1] - W, c[1] + W, 90)
    GX, GY = np.meshgrid(gx, gy)
    gxy = np.column_stack([GX.ravel(), GY.ravel()])
    cell = (gx[1] - gx[0]) * (gy[1] - gy[0])
    maps = {}
    for kern, hh in bw.items():
        f = _kde2d(gxy, loc, kern, hh)
        maps[kern] = (f / (f.sum() * cell)).reshape(GX.shape)    # integrate to 1
    vmax = max(np.percentile(maps[k], 99.5) for k in maps)

    # 1-D cut along the normal through the ridge point
    t = np.linspace(-W, W, 300)
    line = c[None, :] + t[:, None] * nrm[None, :]
    cuts = {k: _kde2d(line, loc, k, bw[k]) for k in bw}

    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.4, 1])
    for j, kern in enumerate(["gaussian", "biweight", "tophat"]):
        a = fig.add_subplot(gs[0, j])
        a.imshow(maps[kern], origin="lower", extent=(c[0] - W, c[0] + W, c[1] - W, c[1] + W),
                 cmap="magma", vmax=vmax)
        rf = np.array([[-box_para / 2, -box_perp / 2], [box_para / 2, -box_perp / 2],
                       [box_para / 2, box_perp / 2], [-box_para / 2, box_perp / 2],
                       [-box_para / 2, -box_perp / 2]])
        bx = c + rf @ np.array([[ct, -st], [st, ct]])
        a.plot(bx[:, 0], bx[:, 1], "c", lw=1.2)
        a.plot([c[0] - W * nrm[0], c[0] + W * nrm[0]], [c[1] - W * nrm[1], c[1] + W * nrm[1]],
               "w--", lw=0.8)
        a.set_title(f"{kern}  (h={bw[kern]:.1f})", fontsize=10)
        a.set_xlabel("xyz"[proj[0]]); a.set_ylabel("xyz"[proj[1]])
    ax1 = fig.add_subplot(gs[1, :])
    for kern in ["gaussian", "biweight", "tophat"]:
        ax1.plot(t, cuts[kern] / cuts[kern].max(), lw=2, label=f"{kern} (h={bw[kern]:.1f})")
    ax1.axvline(0, color="k", lw=0.6, ls=":")
    ax1.set_xlabel("signed distance along ridge normal"); ax1.set_ylabel("density (peak-normalized)")
    ax1.set_title("1-D cut across the shell edge (matched smoothing, σ=%.0f)" % sigma, fontsize=10)
    ax1.legend(fontsize=9)
    fig.suptitle(f"KDE density at a shell edge — Gaussian vs compact vs tophat  ({fname})",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "unc_kernel_density.png")


def fig_hessian_compare(sim=None, proj=(0, 1), h=4.0, m=5, box_perp=24.0, box_para=12.0,
                        n_scms=60000, n_seeds=3000, ridge_density_percentile=30.0,
                        q_min=0.5, r_min=50.0):
    """SCMS subspace from the analytic log-density Hessian vs helit's covariance
    Hessian (drops the -g g^T term). Same data/seeds/box; does the covariance
    form trace edges tighter (higher μ)?"""
    from scuds2 import StreamRidge
    from scuds2.scms import ridge_quality
    from scipy.spatial import cKDTree
    snap = sim or SNAP121
    pos, mass, fname = S.load_debris(snap)
    P = np.ascontiguousarray(pos[:, list(proj)])
    rng = np.random.default_rng(0)
    si = rng.choice(P.shape[0], min(n_scms, P.shape[0]), replace=False)
    Ps, Ws = P[si], mass[si]
    sd = rng.choice(Ps.shape[0], min(n_seeds, Ps.shape[0]), replace=False)
    tree = cKDTree(P); rad = np.hypot(box_para / 2, box_perp / 2) + 1.0

    results = []
    for hess in ["logdensity", "covariance"]:
        sr = StreamRidge(pos=Ps, mass=Ws, h=h, d=1, hessian=hess)
        res = sr.fit(seeds=Ps[sd], tol=1e-4, max_iter=400)
        coords = np.asarray(res.coords); q = ridge_quality(res)
        conv = np.asarray(res.converged); normals = np.asarray(res.eigvecs)[:, :, 0]
        logp = np.asarray(res.log_density); Rc = np.hypot(coords[:, 0], coords[:, 1])
        base = conv & (q > q_min) & (Rc > r_min)
        dthresh = np.percentile(logp[base], ridge_density_percentile)
        good0 = np.where(base & (logp >= dthresh))[0]
        nbrs = tree.query_ball_point(coords[good0], rad, workers=-1)
        mu = np.full(coords.shape[0], np.nan)
        for k, ix in zip(good0, nbrs):
            th = float(np.arctan2(normals[k, 0], normals[k, 1]))
            mu[k], _, _ = _mu_sigma_local(P[ix], coords[k], th, box_perp, box_para, m)
        good = base & (logp >= dthresh) & np.isfinite(mu)
        print(f"{hess}: {good.sum()} pts, μ median={np.nanmedian(mu[good]):.3f}, "
              f"p90={np.nanpercentile(mu[good], 90):.3f}, q_med={np.median(q[good]):.2f}")
        results.append((hess, coords, mu, good))

    lim = np.percentile(np.abs(P), 99.0); la, lb = "xyz"[proj[0]], "xyz"[proj[1]]
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.4))
    for a, (hess, coords, mu, good) in zip(ax, results):
        a.hexbin(P[:, 0], P[:, 1], gridsize=240, bins="log", cmap="Greys",
                 extent=(-lim, lim, -lim, lim))
        sc = a.scatter(coords[good, 0], coords[good, 1], c=mu[good], s=9, cmap="magma",
                       vmin=0, vmax=0.6)
        plt.colorbar(sc, ax=a, fraction=0.046, pad=0.02)
        a.set_aspect("equal"); a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        a.set_xlabel(la); a.set_ylabel(lb)
        a.set_title(f"{hess} Hessian: {good.sum()} pts, median μ={np.nanmedian(mu[good]):.2f}",
                    fontsize=10)
    fig.suptitle(f"SCMS subspace: log-density vs helit-covariance Hessian  "
                 f"(h={h:g}, {fname})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "unc_hessian_compare.png")


def fig_kernel_compare(sim=None, proj=(0, 1), m=5, box_perp=50.0, box_para=25.0,
                       n_scms=60000, n_seeds=3000, ridge_density_percentile=30.0,
                       q_min=0.5, r_min=50.0,
                       configs=(("gaussian", 10.0), ("biweight", 25.0))):
    """Gaussian vs compact-biweight kernel on the same data, same (physical) box:
    does compact support snap the ridge onto the shell edge (higher μ)?"""
    from scuds2 import StreamRidge
    from scuds2.scms import ridge_quality
    from scipy.spatial import cKDTree
    snap = sim or SNAP121
    pos, mass, fname = S.load_debris(snap)
    P = np.ascontiguousarray(pos[:, list(proj)])
    rng = np.random.default_rng(0)
    si = rng.choice(P.shape[0], min(n_scms, P.shape[0]), replace=False)
    Ps, Ws = P[si], mass[si]
    sd = rng.choice(Ps.shape[0], min(n_seeds, Ps.shape[0]), replace=False)
    tree = cKDTree(P)
    rad = np.hypot(box_para / 2, box_perp / 2) + 1.0

    results = []
    for kern, h in configs:
        sr = StreamRidge(pos=Ps, mass=Ws, h=h, d=1, kernel=kern)
        res = sr.fit(seeds=Ps[sd], tol=1e-4, max_iter=400)
        coords = np.asarray(res.coords); q = ridge_quality(res)
        conv = np.asarray(res.converged); normals = np.asarray(res.eigvecs)[:, :, 0]
        logp = np.asarray(res.log_density); Rc = np.hypot(coords[:, 0], coords[:, 1])
        base = conv & (q > q_min) & (Rc > r_min)
        dthresh = np.percentile(logp[base], ridge_density_percentile)
        good0 = np.where(base & (logp >= dthresh))[0]
        nbrs = tree.query_ball_point(coords[good0], rad, workers=-1)
        mu = np.full(coords.shape[0], np.nan)
        for k, idxs in zip(good0, nbrs):
            th = float(np.arctan2(normals[k, 0], normals[k, 1]))
            mu[k], _, _ = _mu_sigma_local(P[idxs], coords[k], th, box_perp, box_para, m)
        good = base & (logp >= dthresh) & np.isfinite(mu)
        print(f"{kern} h={h:g}: {good.sum()} pts, μ median={np.nanmedian(mu[good]):.3f}, "
              f"p90={np.nanpercentile(mu[good], 90):.3f}, max={np.nanmax(mu[good]):.2f}")
        results.append((kern, h, coords, mu, good))

    lim = np.percentile(np.abs(P), 99.0)
    la, lb = "xyz"[proj[0]], "xyz"[proj[1]]
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.4))
    for a, (kern, h, coords, mu, good) in zip(ax, results):
        a.hexbin(P[:, 0], P[:, 1], gridsize=240, bins="log", cmap="Greys",
                 extent=(-lim, lim, -lim, lim))
        sc = a.scatter(coords[good, 0], coords[good, 1], c=mu[good], s=9, cmap="magma",
                       vmin=0, vmax=0.6)
        plt.colorbar(sc, ax=a, fraction=0.046, pad=0.02)
        a.set_aspect("equal"); a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        a.set_xlabel(la); a.set_ylabel(lb)
        a.set_title(f"{kern} (h={h:g}): μ;  {good.sum()} pts, "
                    f"median μ={np.nanmedian(mu[good]):.2f}, p90={np.nanpercentile(mu[good],90):.2f}",
                    fontsize=9)
    fig.suptitle(f"Kernel comparison — Gaussian vs compact biweight  "
                 f"({fname}, box {box_para:.0f}×{box_perp:.0f})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "unc_kernel_compare.png")


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=120); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=None, help="snap dir or .npz (else SCUDS_SIM/default)")
    ap.add_argument("--fig", default="sigma",
                    choices=["sigma", "geometry", "analytic", "decomp", "proj", "bw", "box", "map", "kernel", "kdensity", "hsweep", "hessian", "h19", "both"],
                    help="run one stage at a time (sigma is light; the rest run SCMS)")
    args = ap.parse_args()
    import time
    M.seed_rng(11)
    if args.fig in ("sigma", "both"):
        t0 = time.time(); fig_sigma_estimators(args.sim); print(f"  [sigma fig {time.time()-t0:.0f}s]")
    if args.fig in ("geometry", "both"):
        t0 = time.time(); fig_geometry(args.sim); print(f"  [geometry fig {time.time()-t0:.0f}s]")
    if args.fig in ("analytic", "both"):
        t0 = time.time(); fig_geometry_analytic(args.sim); print(f"  [analytic fig {time.time()-t0:.0f}s]")
    if args.fig in ("decomp", "both"):
        t0 = time.time(); fig_mu_decomp(args.sim); print(f"  [decomp fig {time.time()-t0:.0f}s]")
    if args.fig in ("proj", "both"):
        t0 = time.time(); fig_projections(args.sim); print(f"  [proj fig {time.time()-t0:.0f}s]")
    if args.fig in ("bw", "both"):
        t0 = time.time(); fig_bandwidth(args.sim); print(f"  [bw fig {time.time()-t0:.0f}s]")
    if args.fig in ("box", "both"):
        t0 = time.time(); fig_box_view(args.sim); print(f"  [box fig {time.time()-t0:.0f}s]")
    if args.fig in ("map", "both"):
        t0 = time.time(); fig_ridge_map(args.sim); print(f"  [map fig {time.time()-t0:.0f}s]")
    if args.fig in ("kernel", "both"):
        t0 = time.time(); fig_kernel_compare(args.sim); print(f"  [kernel fig {time.time()-t0:.0f}s]")
    if args.fig in ("kdensity", "both"):
        t0 = time.time(); fig_kernel_density(args.sim); print(f"  [kdensity fig {time.time()-t0:.0f}s]")
    if args.fig in ("hsweep", "both"):
        t0 = time.time(); fig_h_sweep(args.sim); print(f"  [hsweep fig {time.time()-t0:.0f}s]")
    if args.fig in ("hessian", "both"):
        t0 = time.time(); fig_hessian_compare(args.sim); print(f"  [hessian fig {time.time()-t0:.0f}s]")
    if args.fig in ("h19", "both"):
        t0 = time.time(); fig_h19_faithful(args.sim); print(f"  [h19 fig {time.time()-t0:.0f}s]")
    print("done")
