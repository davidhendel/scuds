"""Clean summary figures of the scuds2 performance/scaling findings.

Renders the *measured* numbers from the labs (kde_kernel_lab, spatial_kde_lab,
mu_grid_test, the end-to-end fits, the helit benchmark) into a durable set of plots —
no GPU needed. The detection/μ figures (unc_*.png, asym_*.png) are generated separately
by asymmetry_uncertainty.py / asymmetry_bakeoff.py. See docs/figures.md for the index.

    python3 scripts/summary_plots.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGS = os.path.join(os.path.dirname(__file__), "figs")
os.makedirs(FIGS, exist_ok=True)


def _save(fig, name):
    p = os.path.join(FIGS, name)
    fig.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def performance_findings():
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))

    # 1. full-1M fit time across the optimization stages
    stages = ["CPU\n(einsum)", "GPU\neinsum", "GPU\nelementwise", "GPU\nelem+grid"]
    times = [2400.0, 145.0, 62.0, 1.5]                     # s (CPU ~40min est.; grid incl. bin)
    a = ax[0, 0]
    bars = a.bar(stages, times, color=["#999", "#d68", "#6a9", "#28a"])
    a.set_yscale("log"); a.set_ylabel("full-1M fit (s, log)")
    a.set_title("Performance arc: full-million ridge fit")
    for b, t in zip(bars, times):
        a.text(b.get_x() + b.get_width()/2, t, f"{t:g}s", ha="center", va="bottom", fontsize=8)

    # 2. elementwise vs einsum kernel (200k x 2000): time + peak memory
    a = ax[0, 1]
    labels = ["einsum", "elementwise"]
    t_ms = [26.6, 2.2]; mem = [6.46, 0.07]
    x = np.arange(2)
    a.bar(x - 0.2, t_ms, 0.4, label="time (ms)", color="#6a9")
    a2 = a.twinx()
    a2.bar(x + 0.2, mem, 0.4, label="peak GPU (GB)", color="#d68")
    a.set_xticks(x); a.set_xticklabels(labels)
    a.set_ylabel("step time (ms)"); a2.set_ylabel("peak GPU mem (GB)")
    a.set_title("Elementwise kernel: 12× faster, 90× less mem\n(parity to machine-ε; N=2e5, M=2e3)")
    a.legend(loc="upper center"); a2.legend(loc="upper right")

    # 3. N-scan: dense (∝N) vs gridded super-particles (~const)
    a = ax[0, 2]
    N = np.array([50e3, 100e3, 200e3, 400e3, 976e3])
    dense = [1.34, 1.36, 2.42, 3.80, 11.17]; grid = [0.25, 0.78, 1.35, 1.32, 1.34]
    a.plot(N, dense, "o-", label="dense (full N)", color="#d68")
    a.plot(N, grid, "s-", label="grid (super-particles)", color="#28a")
    a.set_xscale("log"); a.set_xlabel("N particles"); a.set_ylabel("step (ms)")
    a.set_title("Super-particle grid: ~const in N (8.3× at 1e6)")
    a.legend()

    # 4. cell-size scan: accuracy (normal err) vs M_cells, at full N
    a = ax[1, 0]
    cellfrac = [0.2, 0.33, 0.5, 0.75, 1.0, 1.5]
    mcells = [50922, 26433, 15672, 9162, 6116, 3322]
    nerr = [0.020, 0.052, 0.114, 0.338, 0.551, 2.445]
    a.plot(cellfrac, nerr, "o-", color="#28a")
    a.axhline(0.1, ls="--", color="#999", lw=1)
    a.axvline(0.333, ls=":", color="#d68", lw=1)
    a.set_xlabel("cell size / h"); a.set_ylabel("ridge normal error (deg, median)")
    a.set_title("Cell size = accuracy knob (h/3 default)\nspeed ~const below ~50k cells")
    for cf, mc, ne in zip(cellfrac, mcells, nerr):
        a.annotate(f"{mc//1000}k", (cf, ne), fontsize=7, xytext=(2, 3), textcoords="offset points")

    # 5. spatial GATHER vs dense (it LOSES on GPU) at f_h 5/3/2
    a = ax[1, 1]
    fh = ["f_h=5\n(production)", "f_h=3", "f_h=2"]
    dense_g = [4.07, 2.39, 1.90]; gather = [23.15, 2.51, 1.61]
    x = np.arange(3)
    a.bar(x - 0.2, dense_g, 0.4, label="dense (fused)", color="#28a")
    a.bar(x + 0.2, gather, 0.4, label="gather (KD-tree-style)", color="#d68")
    a.set_xticks(x); a.set_xticklabels(fh)
    a.set_ylabel("step (ms)")
    a.set_title("Spatial gather LOSES on GPU (5.6× at f_h=5)")
    a.legend()

    # 6. helit (CPU) vs scuds2 (GPU) head-to-head @ 100k x 2000
    a = ax[1, 2]
    bars = a.bar(["helit\n(CPU, KD-tree)", "scuds2\n(GPU, elementwise)"], [112.0, 2.09],
                 color=["#999", "#28a"])
    a.set_yscale("log"); a.set_ylabel("fit (s, log)")
    a.set_title("vs the 2019 helit stack: ~54×\n(N=1e5, M=2e3)")
    for b, t in zip(bars, [112.0, 2.09]):
        a.text(b.get_x() + b.get_width()/2, t, f"{t:g}s", ha="center", va="bottom", fontsize=8)

    fig.suptitle("scuds2 performance & scaling findings", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "findings_performance.png")


def mu_findings():
    """μ on full data vs gridded super-particles (use full data)."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    a = ax[0]
    labels = ["full\n(reference)", "grid\nmass-weighted", "grid\nnaive"]
    med = [0.419, 0.428, 0.447]; mad = [0.0, 0.042, 0.129]
    x = np.arange(3)
    a.bar(x, med, 0.5, yerr=mad, capsize=4, color=["#28a", "#6a9", "#d68"])
    a.set_xticks(x); a.set_xticklabels(labels)
    a.set_ylabel("median μ  (bar) / median |Δ vs full| (err)")
    a.set_title("μ must be measured on full data")
    a = ax[1]
    a.bar(["grid mass-wt", "grid naive"], [0.82, 0.035], color=["#6a9", "#d68"])
    a.set_ylabel("per-point correlation with full-data μ"); a.set_ylim(0, 1)
    a.set_title("naive grid-μ is uncorrelated (0.035)")
    fig.suptitle("μ on super-particles vs full data (mu_grid_test.py)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "findings_mu_full_vs_grid.png")


if __name__ == "__main__":
    performance_findings()
    mu_findings()
    print("done")
