"""Generate visual comparison plots into results/.

- parity_overlay.png : synthetic data + EuDirSCMS reference ridge vs scuds2 JAX
  ridge (they should coincide; max|Δ| in the title).
- e2e_ridge.png      : real scfgpu snapshot (subsampled, grey) + recovered ridge
  colored by log-density and by terminal convergence error.
- e2e_quality.png     : ridge colored by perpendicular curvature −λ_min
  (ridge strength) — free from the spectral decomposition (hook 2.1).

Run: `python scripts/make_plots.py`
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "tests"))

RESULTS = os.path.join(_ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def plot_parity():
    from test_parity import run_parity, _make_data
    diff, ref, jx = run_parity(weighted=False)
    data = _make_data(0)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(data[:, 0], data[:, 1], s=6, c="0.7", alpha=0.5, label="data", edgecolor="none")
    ax.scatter(ref[:, 0], ref[:, 1], s=70, facecolors="none", edgecolors="C3",
               linewidths=1.6, label="EuDirSCMS reference")
    ax.scatter(jx[:, 0], jx[:, 1], s=12, c="C0", label="scuds2 (JAX)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"Parity: reference vs scuds2 ridge   (max|Δ| = {diff.max():.2e})")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    out = os.path.join(RESULTS, "parity_overlay.png")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    print("wrote", out, f"(max|Δ|={diff.max():.2e})")


def plot_e2e():
    from test_snaps import run_e2e, _find_snap
    snap = _find_snap()
    if snap is None:
        print("SKIP e2e plots: no snapshot found")
        return
    res, data, info = run_e2e(snap)
    c = np.asarray(res.coords)
    logp = np.asarray(res.log_density)
    pg = np.asarray(res.proj_grad)
    evals = np.asarray(res.eigvals)

    # two-panel: density and convergence error
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, val, label, cmap in [
        (axes[0], logp, "log density", "viridis"),
        (axes[1], np.log10(pg + 1e-12), "log10 proj-grad (conv error)", "magma"),
    ]:
        ax.scatter(data[:, 0], data[:, 1], s=3, c="0.8", alpha=0.3, edgecolor="none")
        sc = ax.scatter(c[:, 0], c[:, 1], s=8, c=val, cmap=cmap)
        fig.colorbar(sc, ax=ax, label=label, shrink=0.8)
        ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    axes[0].set_title(f"scuds2 ridge on real snap  (N={info['n_data']}, "
                      f"conv={info['conv_frac']:.2f}, h={info['h']:.1f})")
    axes[1].set_title("convergence error per ridge point")
    out = os.path.join(RESULTS, "e2e_ridge.png")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    print("wrote", out)

    # ridge strength: perpendicular curvature = -lambda_min (smallest eigenvalue)
    strength = -evals[:, 0]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(data[:, 0], data[:, 1], s=3, c="0.85", alpha=0.3, edgecolor="none")
    vmax = np.nanpercentile(strength, 98)
    sc = ax.scatter(c[:, 0], c[:, 1], s=10, c=strength, cmap="plasma", vmax=vmax)
    fig.colorbar(sc, ax=ax, label=r"ridge strength  $-\lambda_{\min}$", shrink=0.8)
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("ridge strength (perpendicular curvature)")
    out = os.path.join(RESULTS, "e2e_quality.png")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    plot_parity()
    plot_e2e()
    print("PLOTS DONE")
