"""Asymmetry-metric bake-off for SCUDS cross-sections.

Tries a spread of ways to quantify the asymmetry of the across-ridge density
profile (symmetric ~ stream, one-sided edge ~ shell), beyond the paper's
orthogonal-series mu, with a common sign-flip-null S/N so every metric is
comparable. Metrics + significance live in ``asymmetry_metrics``; the data layer
(swappable sim, radial OR real-SCMS cross-sections) lives in ``sim_sources``.

Cross-section source:
  --source radial : 1-D radial profiles across the N(r) caustics (default).
  --source scms   : *real* scuds2 SCMS ridge points; the perpendicular profile is
                    cut with the ridge-normal eigenvector (morphology.gen_test_set).
Swap the sim with --sim /path/to/snaps (or the SCUDS_SIM env var).

Figures (scripts/figs/):
  asym_controls.png    - synthetic stream / sharp cliff / rounded-inset shell
  asym_centering.png   - metric z vs ridge-vs-peak offset (the inset caveat)
  asym_realshells.png  - real shell cross-sections vs a symmetric reference
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/claude-1000/mpl")
import matplotlib.pyplot as plt

import asymmetry_metrics as M
import sim_sources as S

OUT = "/home/david/hobby/scuds/scripts/figs"
RNG = np.random.default_rng(7)
N_CAP = 400


def skewnormal_glrt(y):
    """Parametric edge check: skew-normal alpha + GLRT vs normal (chi2_1)."""
    try:
        a, loc, sc = stats.skewnorm.fit(y)
        ll1 = np.sum(stats.skewnorm.logpdf(y, a, loc, sc))
        ll0 = np.sum(stats.norm.logpdf(y, y.mean(), y.std()))
        return float(a), float(np.sign(a) * np.sqrt(max(2 * (ll1 - ll0), 0.0)))
    except Exception:
        return np.nan, 0.0


def evaluate(samples, center):
    y = np.asarray(samples, float) - center
    if y.size > N_CAP:
        y = RNG.choice(y, size=N_CAP, replace=False)
    out = {name: M.metric_z(fn, y) for name, fn, _ in M.METRICS}
    out["skewnorm-a"] = skewnormal_glrt(y)
    return out


def ridge_and_peak(samples, bw="scott"):
    s = np.asarray(samples, float)
    g = np.linspace(s.min(), s.max(), 600)
    ridge = g[np.argmax(stats.gaussian_kde(s, bw_method=bw)(g))]
    h, edges = np.histogram(s, bins=max(20, int(np.sqrt(s.size))))
    peak = (0.5 * (edges[1:] + edges[:-1]))[np.argmax(h)]
    return ridge, peak, g, stats.gaussian_kde(s, bw_method=bw)(g)


# --------------------------------------------------------------------------
# synthetic cross-sections
# --------------------------------------------------------------------------
def gen_stream(n=4000, sigma=1.0):
    return RNG.normal(0, sigma, n)


def _fold(n, length=4.0, soften=0.0):
    s = -length * (1 - RNG.uniform(0, 1, n)) ** 2      # ~ (-s)^(-1/2) on [-L,0]
    return s + (RNG.normal(0, soften, n) if soften > 0 else 0.0)


def gen_cliff(n=4000):
    return _fold(n, soften=0.0)


def gen_rounded_shell(n=4000, soften=0.6):
    return _fold(n, soften=soften)


# --------------------------------------------------------------------------
# plotting helper
# --------------------------------------------------------------------------
def bar_z(ax, res, title):
    names = [m[0] for m in M.METRICS] + ["skewnorm-a"]
    kinds = [m[2] for m in M.METRICS] + ["C"]
    zs = [res[n][1] for n in names]
    ax.bar(range(len(names)), zs, color=[M.color_for(k) for k in kinds])
    ax.axhline(0, color="k", lw=0.6)
    for s in (3, -3):
        ax.axhline(s, color="grey", lw=0.6, ls=":")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("z (S/N vs symmetric null)")
    ax.set_title(title, fontsize=10)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def fig_controls():
    cases = [("stream (Gaussian)", gen_stream()),
             ("sharp cliff shell", gen_cliff()),
             ("rounded inset shell", gen_rounded_shell())]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for col, (title, samp) in enumerate(cases):
        ridge, peak, g, dens = ridge_and_peak(samp)
        res = evaluate(samp, ridge)
        ax = axes[0, col]
        ax.hist(samp, bins=60, density=True, color="0.8")
        ax.plot(g, dens, "k", lw=1.2)
        ax.axvline(ridge, color="C0", lw=1.4, label=f"ridge={ridge:.2f}")
        ax.axvline(peak, color="C3", lw=1.0, ls="--", label=f"peak={peak:.2f}")
        ax.set_title(title, fontsize=10); ax.legend(fontsize=7)
        ax.set_xlabel("across-ridge coord")
        bar_z(axes[1, col], res, f"inset = ridge-peak = {ridge-peak:+.2f}")
    fig.suptitle("Asymmetry metrics on synthetic cross-sections "
                 "(blue=rank/A, red=moment&edge/C, grey=paper mu)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "asym_controls.png")


def fig_centering():
    samp = gen_rounded_shell(n=6000, soften=0.6)
    ridge, peak, _, _ = ridge_and_peak(samp)
    width = np.std(samp)
    offsets = np.linspace(-1.2, 1.2, 17)
    curves = {n: [evaluate(samp, peak + o * width)[n][1] for o in offsets]
              for n, _, _ in M.METRICS}
    fig, ax = plt.subplots(figsize=(12, 7))
    for name, _, kind in M.METRICS:
        ax.plot(offsets, curves[name], marker="o", ms=3, label=name,
                color=M.color_for(kind),
                ls="-" if kind == "A" else ("--" if kind == "C" else ":"))
    ax.axvline((ridge - peak) / width, color="k", lw=1.2,
               label=f"SCMS ridge inset ({(ridge-peak)/width:+.2f} sigma)")
    ax.axvline(0, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("center offset from density peak  [units of profile sigma]")
    ax.set_ylabel("metric z (S/N vs symmetric null)")
    ax.set_title("Sensitivity of each asymmetry metric to where the ridge sits "
                 "(rounded shell, inset ridge)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    _save(fig, "asym_centering.png")


def _radial_windows(sim):
    xs, fname = S.radial_cross_sections(sim, n_shells=2)
    windows = [(x["label"], x["samples"] - x["r_edge"]) for x in xs]
    windows.append(("(synthetic) stream ref", gen_stream(4000, 8.0)))
    return windows, fname


def _scms_windows(sim):
    nbs, P, shell_r, fname = S.scms_neighborhoods(sim, n_points=8, h=15.0, proj=(0, 2))
    # pick two well-separated, high-quality ridge points
    nbs = sorted(nbs, key=lambda d: -d["quality"])[:2]
    windows = []
    for k, nb in enumerate(nbs):
        perp = S.extract_perp(nb["local"], nb["coord"], nb["theta"], 44.0, 20.0)
        windows.append((f"SCMS ridge {k} (q={nb['quality']:.2f})", perp - np.median(perp)))
    windows.append(("(synthetic) stream ref", gen_stream(4000, 8.0)))
    return windows, f"{fname} SCMS r={shell_r:.0f}"


def fig_realshells(source, sim):
    windows, tag = (_scms_windows(sim) if source == "scms" else _radial_windows(sim))
    ncol = len(windows)
    fig, axes = plt.subplots(2, ncol, figsize=(4.6 * ncol, 7.8))
    for col, (title, samp) in enumerate(windows):
        ridge, peak, g, dens = ridge_and_peak(samp)
        res = evaluate(samp, ridge)
        ax = axes[0, col]
        ax.hist(samp, bins=50, density=True, color="0.8")
        ax.plot(g, dens, "k", lw=1.1)
        ax.axvline(ridge, color="C0", lw=1.3, label="ridge (KDE max)")
        ax.axvline(peak, color="C3", lw=1.0, ls="--", label="peak (hist)")
        ax.set_title(f"{title}\ninset={ridge-peak:+.2f}, n={samp.size}", fontsize=9)
        ax.set_xlabel("across-ridge coord"); ax.legend(fontsize=7)
        bar_z(axes[1, col], res, "")
    fig.suptitle(f"Cross-sections [{source}] ({tag}) vs a symmetric reference  "
                 "(sign of z = tail side; |z| = detection S/N)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "asym_realshells.png")


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=120); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=None, help="snap dir or .npz (else SCUDS_SIM/default)")
    ap.add_argument("--source", default="radial", choices=["radial", "scms"])
    args = ap.parse_args()
    M.seed_rng(7)
    fig_controls()
    fig_centering()
    fig_realshells(args.source, args.sim)
    print("done")
