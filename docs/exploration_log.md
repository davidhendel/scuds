# Exploration log

What we tried building scuds2, what we learned, and where each result lives. The work
fell into two arcs: **(A) the μ morphology metric + its uncertainty**, and **(B) the
performance/scaling push** that took a full-million-particle ridge fit from infeasible to
~1.5 s. The deep write-ups are in [asymmetry_morphology.md](asymmetry_morphology.md),
[methods_comparison.md](methods_comparison.md), and PLAN.md §4.9/§4.13 — this is the
cohesive index, with verdicts and pointers to the figures, tests, and tools.

---

## A. The μ morphology metric and its uncertainty

The orthogonal-series asymmetry μ (Hendel 2019, Eq. 6: `Σ|b̂_j| / Σ(|â_j|+|b̂_j|)`,
amplitudes not power, median over ridge points). Full treatment in
[asymmetry_morphology.md](asymmetry_morphology.md). Highlights:

- **Metric bake-off** — tried skew, L-skew, medcouple, signed-rank, folded-rank-sum,
  triples, edge-sidedness vs the published μ. μ holds up; the others add noise.
  (`asymmetry_bakeoff.py`, `asym_*.png`)
- **σ(μ) in closed form** — bootstrap vs jackknife vs an analytic coefficient-covariance
  delta method (Weinberg-style); the `|·|` kink degrades the analytic σ when coefficients
  are near zero. (`asymmetry_metrics.py`, `unc_sigma_estimators.png`)
- **Geometry error** — the parts counting-σ drops: ridge-angle σ_θ (Hessian eigengap,
  circular std on the doubled angle) and ridge-position σ_c (1-D mode-location SE at the
  SCMS bandwidth), propagated into μ by an autodiff delta method — no resampling.
  (`mu_geometry_sensitivities`, `geom_sigma_mu`; `unc_geometry*.png`)

These are productionised: `mu_sigma_box` (μ + counting σ), `mu_geometry_sensitivities`,
`geom_sigma_mu` in `morphology.py`; `tests/test_morphology.py`.

---

## B. "Why does tracing lag the 2019 stack?" — a string of dead ends, then the real lever

- **Kernel — ruled out.** Tophat vs Gaussian vs biweight made no difference; the density
  field is kernel-insensitive at matched bandwidth, and helit's `manifold()` is **hardwired
  to Gaussian** anyway, so the 2019 `kernel='uniform'` never touched ridge tracing.
  (`unc_kernel_compare.png`, `unc_kernel_density.png`)
- **Bandwidth — the actual lever.** *(I initially concluded "small h"; that was wrong — an
  artifact of a subsampled + hard-filtered sweep. Corrected.)* H19 ran at `h/R ≈ 0.06`, so
  this sim's R≈165 shell wants **h≈11, not 3–4**. (`unc_h_sweep.png`, `unc_h19_faithful.png`)
- **Seeding & filtering.** H19 used **5000** seeds on full data with a *central mask only* —
  no quality/density-percentile cut. Our `q>0.5 ∧ density>p30` filter was gutting coverage.
- **Projection geometry.** Radial-orbit shells project as face-on polar caps → the line of
  sight symmetrises μ; planar (in-plane) shells preserve the asymmetry. (`unc_projections.png`)
- **Hessian (log-density vs covariance)** — indistinguishable for detection (median μ 0.533
  vs 0.534): the `g gᵀ` term is tangent-aligned at the ridge. (`unc_hessian_compare.png`)

Verdict: tracing lagged because of **effective over-smoothing + over-filtering +
subsampling**, not the metric, kernel, or Hessian. Fix: `h ∼ R/15`, central-mask-only,
ample data + ~5000 seeds.

---

## C. Performance & scaling (the main arc)

| # | Tried | Verdict | Where |
|---|---|---|---|
| 1 | **Enable the GPU** | Env was silently CPU-only (WSL driver lib path + the tool sandbox); idle RTX 3090. ~15–17×, full data feasible. | memory `gpu-sandbox-access` |
| 2 | **Profile the fit** | Loop is 93% of runtime; a step is **100% KDE reduction** (the 2×2 eigh is free); convergence is slow but the ridge *position* stabilises by iter ~100. | `profile_scms.py` |
| 3 | **Elementwise kernel** | Kill the einsum/`outer`; fused `(N,)`-reductions. **12× faster, ~90× less memory**, parity to machine-ε. Folded into `kde.py` (D=2 path). | `kde_kernel_lab.py`, PLAN §4.9 |
| 4 | **Convergence levers** | Looser **rtol (1e-3): ~1.7×**, position-safe — *adopted direction*. **Over-relaxation (α≈2): ~3.4× combined** — *noted, not adopted* (overshoot risk; parity is α=1). | PLAN §4.13 |
| 5 | **Spatial gather (KD-tree-style)** | **LOSES on GPU — 5.6× slower** at production `f_h`: scattered reads + a per-iteration neighbour query cost more than the ~5× FLOPs saved. Don't pursue on GPU. | `spatial_kde_lab.py` |
| 6 | **Super-particle grid (bin → dense)** | **WINS — ~8× per-step, ~95× end-to-end** at N=10⁶; occupied cells saturate, so grid time is ~constant in N; ridge normal preserved to <0.1°. Folded into `grid.py` + `StreamRidge(grid_cell)`. | `spatial_kde_lab.py --scan/--scan-cell`, PLAN §4.9 |
| 7 | **Measure μ on the grid?** | **No** — μ is an unweighted count statistic: naive grid-μ is broken (corr 0.035 vs full), mass-weighted is a noisy proxy (corr 0.82). Measure μ on **full data** (the hybrid). | `mu_grid_test.py` |
| 8 | **Benchmark legacy helit** | Rebuilt the C ext (numpy-2 `elsize` patch + the py3 `ms_c.c`); **112 s @ 100k×2000 on CPU vs 2.1 s scuds2 on GPU = ~54×**. helit's KD-tree is a fine *CPU* algorithm with no GPU path. | rebuilt `~/hobby/helit/ms` |
| 9 | **Remove `seed_batch`** | It existed only to bound the einsum's `(M,N,D)` OOM; the elementwise kernel + grid made memory flat → removed everywhere. | this refactor |

### The performance arc, in one line

Full-1M ridge fit: **CPU-only (infeasible, ~40 min) → GPU + einsum (~145 s) → GPU +
elementwise (~62 s) → GPU + elementwise + grid (~0.65 s + 0.8 s one-time bin).** From
"can't run it" to ~1.5 s.

### A cautionary note on the benchmarking itself

The GPU numbers were repeatedly corrupted by my own overlapping jobs: **JAX preallocates
75% of the card per process**, so any two concurrent fits thrash, and my isolation guard
was useless because heredoc code is fed via stdin (so `pgrep -f` only saw `python3 -`).
Plus the user's scfgpu sim legitimately holds ~19 GB. Clean numbers require **one job at a
time, `XLA_PYTHON_CLIENT_PREALLOCATE=false`**.

---

## D. The productionising refactor

The hybrid as the default model:

- **Hybrid default** — `grid_cell="auto"` bins large N (>50k) to super-particles for the
  SCMS density, keeps full data for μ. Raw-data SCMS via `grid_cell=None`.
- **Entry points** — `StreamRidge(pos, mass)` (particles), `StreamRidge.from_image(image,
  cell)` (pixels → weighted points; the super-particle grid *is* an image),
  `io.from_scfgpu_snap` (snapshots).
- **μ on full data** — `fit(morphology="full")` finds the ridge on the grid, measures μ over
  full data via a KD-tree box gather.
- **No batching** — `seed_batch` removed.

---

## Tools & labs (reusable)

| Tool | Purpose |
|---|---|
| `profile_scms.py` | Phase breakdown, compile-vs-run, iteration count, KDE-vs-eigh, op trace |
| `kde_kernel_lab.py` | Elementwise vs einsum KDE: parity + time + peak memory |
| `spatial_kde_lab.py` | Dense vs gather vs gridded super-particles; `--scan` (N) / `--scan-cell` |
| `mu_grid_test.py` | μ on full data vs gridded super-particles |
| `benchmark.py` | scuds2 (JAX) vs EuDirSCMS (NumPy) apples-to-apples |
| `asymmetry_*.py` | The μ metric, σ studies, and the shell-detection figures |
