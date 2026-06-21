# Figure index

Every figure in `scripts/figs/` (and `results/`), what it shows, and what generates it.
A durable "look back" catalogue. **Bold** = the headline figure for a finding.

## Performance & scaling  (`summary_plots.py` — renders measured numbers, no GPU)

| Figure | Shows |
|---|---|
| **`findings_performance.png`** | 6-panel summary: the perf arc (CPU→GPU→elementwise→grid), elementwise-vs-einsum (12×/90×), N-scan (grid ~const in N), cell-size accuracy knob, spatial-gather-loses, helit-vs-scuds2 (54×). |
| **`findings_mu_full_vs_grid.png`** | μ on super-particles vs full data: naive grid-μ uncorrelated (0.035), mass-weighted a noisy proxy (0.82) → measure μ on full data. |

## Shell detection  (`asymmetry_uncertainty.py --fig …`)

| Figure | Shows |
|---|---|
| **`unc_h19_faithful.png`** | 3-panel: small-h confetti vs h≈R/15 clean arcs vs hard-filter coverage loss — the H19-faithful recipe. |
| **`unc_hessian_compare.png`** | log-density vs covariance (∇²p/p) Hessian — indistinguishable for detection. |
| `unc_h_sweep.png` | bandwidth sweep — **cautionary**: the subsampled+filtered sweep that wrongly suggested "small h"; superseded by `unc_h19_faithful`. |
| `unc_kernel_compare.png`, `unc_kernel_density.png` | Gaussian / biweight / tophat KDE at a shell edge — kernel-insensitive at matched bandwidth. |
| `unc_ridge_map.png`, `unc_config_space.png` | config-space ridge maps coloured by quality / μ / significance. |
| `unc_projections.png` | all data/ridge projections — picking an observable (non-line-of-sight) plane. |
| `unc_map_decomp.png` | per-point box + symmetric/asymmetric μ decomposition at a chosen shell edge. |

## μ metric & uncertainty  (`asymmetry_uncertainty.py`, `asymmetry_bakeoff.py`)

| Figure | Shows |
|---|---|
| `unc_sigma_estimators.png` | σ(μ): bootstrap vs jackknife vs analytic coefficient-covariance. |
| `unc_geometry.png`, `unc_geometry_analytic.png` | geometry error (ridge angle + position) propagated into μ. |
| `unc_mu_decomp.png`, `unc_box_view.png` | the box + Fourier sym/asym decomposition (Hendel-2019-style). |
| `unc_bandwidth.png` | a bandwidth view on the cross-section. |
| `asym_controls.png`, `asym_centering.png`, `asym_realshells.png` | the metric bake-off on synthetic + real shell edges. |

## Parity & end-to-end  (`make_plots.py` → `results/`)

| Figure | Shows |
|---|---|
| `parity_overlay.png` | scuds2 JAX ridge vs the EuDirSCMS reference (parity). |
| `e2e_ridge.png`, `e2e_quality.png` | end-to-end ridge, coloured by `ridge_quality`. |

## Regenerating

- Summary findings: `python3 scripts/summary_plots.py` (fast, no GPU).
- Detection / μ: `python3 scripts/asymmetry_uncertainty.py --fig {h19,hessian,kernel,sigma,geometry,…}` and
  `python3 scripts/asymmetry_bakeoff.py` (GPU; set `LD_LIBRARY_PATH=/usr/lib/wsl/lib`, one job at a time — see the
  benchmarking note in [exploration_log.md](exploration_log.md)).
- Parity/e2e: `python3 scripts/make_plots.py`.
