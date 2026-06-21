# SCUDS2 build plan

Companion to [COMPARISON.md](COMPARISON.md). COMPARISON.md is the static
analysis of the three reference implementations (Eu/DirSCMS, dredge,
scuds). This document is the forward plan: how SCUDS2 gets built, in what
order, and what the architectural commitments are.

**Documentation map**: [methods_comparison.md](docs/methods_comparison.md) (scuds2 vs
the four references — log-density, the `g gᵀ` Hessian, super-particles/image), 
[exploration_log.md](docs/exploration_log.md) (everything we tried + verdicts),
[figures.md](docs/figures.md) (figure index), [asymmetry_morphology.md](docs/asymmetry_morphology.md)
(the μ metric + uncertainty). Performance findings are in §4.9 / §4.13 below.

**Status**: Phase 1 parity gate green; GPU + elementwise kernel + super-particle grid
landed (full-1M fit ~1.5 s). The **hybrid is the default model**: `StreamRidge` bins
large N to super-particles (`grid_cell="auto"`) for ridge-finding and measures μ on full
data (`fit(morphology="full")`); raw-data SCMS via `grid_cell=None`. Entry points:
`StreamRidge(pos, mass)`, `StreamRidge.from_image(image, cell)`, `io.from_scfgpu_snap`.
The old `seed_batch` chunking is removed (elementwise kernel + grid made it obsolete).

---

## 1. Packaging and shape

SCUDS2 is a **standalone JAX library**. It has no Python dependency on
scfgpu. Its public API takes plain arrays:

```python
from scuds2 import StreamRidge

sr = StreamRidge(pos=arr_xy, mass=mass)        # arr_xy: (N, 2), mass: (N,)
sr.fit(seeds=...)
ridge = sr.ridge                                # dataclass; see §2.1
```

The only scfgpu-aware code is a single adapter (~10 lines, knows the NPZ
schema):

```python
from scuds2.io import from_scfgpu_snap
sr = from_scfgpu_snap(snap_path)
```

### Why standalone

Two use cases drive this:

1. **Single observed system.** User imports scfgpu, runs a sim, and wants
   to compare its ridge to an observed catalogue (or image). Observations
   don't come as scfgpu NPZs.
2. **Cosmologically-motivated grid.** A bank of scfgpu snaps processed in
   batch by SCUDS2.

Tightly coupling SCUDS2 to scfgpu would handle (2) but break (1). The
Phase-2 extension list — especially image→KDE — reinforces this: SCUDS2
needs to accept inputs scfgpu doesn't produce.

### Tradeoff

The NPZ schema lives in two places (scfgpu writes it, scuds2 reads it).
A schema change is a ~10-line edit in two repos. Cheap, and explicit;
better than implicit coupling.

---

## 2. Four design hooks for v1

These do not add v1 *features* — they shape the v1 API so Phase-2
extensions slot in without rewriting the core. All four adopted.

### 2.1 Output more than coords

Per converged ridge point, return:

- `coords: (M, 2)` — ridge position
- `eigvals: (M, 2)` — Hessian (of log-density) eigenvalues, sorted ascending
- `eigvecs: (M, 2, 2)` — corresponding eigenvectors
- `log_density: (M,)` — log p̂ at the converged point (this is CRISPy's
  `pj = mean(c)` up to a normalization constant; useful for downstream
  density-based filtering)
- `proj_grad: (M,)` — terminal value of the convergence criterion
- `converged: (M,)` bool — did the seed reach `tol` in `max_iter`?

Costs nothing extra at runtime (`eigh` already returns eigvals/eigvecs).
Unlocks (as post-processing, no core changes):

- Eigenvalue-ratio "ridge strength" classification (Eberly 1996)
- Bootstrap uncertainty without redoing the spectral decomposition
- Catastrophe-theoretic / Morse classification
- Filtering "weak" ridge points before skeletonization

### 2.2 Seeding API: array OR strategy

```python
sr.fit(seeds=arr)                                          # explicit (M, 2)
sr.fit(seed_strategy="data", n_seeds=2000)                 # v1
sr.fit(seed_strategy="uniform_grid", n_seeds=...)          # Phase 2
sr.fit(seed_strategy="density_weighted_grid", n_seeds=...) # Phase 2
sr.fit(seed_strategy="density_cut", threshold=...)         # Phase 2
```

v1 implements `"data"` with optional subsample. Other strategies are pure
additions later.

### 2.3 Bandwidth: scalar OR `(N,)` array

The inner loop reads `h` through one broadcast. Accepting either scalar
or `(N,)` is one `jnp.atleast_1d` and a shape-aware reduction. Adaptive
bandwidth then becomes "supply a different `h`" without touching the
SCMS step.

### 2.4 KDE backend interface

The SCMS step depends on the KDE only through these per-query-point values:

- `log_p(x)`
- `∇ log_p(x)`
- `H log_p(x)` (Hessian of log-density)

Wrap behind a small interface:

```python
class KDE:
    def log_p_grad_hess(self, x):
        """x: (D,) -> (log_p: scalar, grad: (D,), hess: (D, D))"""
```

v1 ships `PointKDE` (Gaussian sum over weighted data points). Phase 2
adds `GridKDE` (FFT convolution + bicubic interp of derivatives) for
image input, and possibly `KDTreeKDE` if N ever grows past ~1e6.

This is the only hook with non-trivial up-front cost; deferring it would
mean rewriting the SCMS inner loop later.

---

## 3. Phase 1: parity sprint

Goal: a JAX-native SCMS that matches the legacy `scuds/mspy.py` use case
(D=2, d=1, mass-weighted) on the existing test snapshots, with no C
dependency.

### 3.1 Algorithm: port target

`EuDirSCMS/WeightedDirSCMS/SCMS_fun.py::SCMS_Log_KDE` (lines 237–343).
Detailed porting notes in
[COMPARISON.md §5](COMPARISON.md#5-concrete-jax-port-plan). Settled
choices:

- Log-density form (`SCMS_Log_KDE`, not `SCMS_KDE`)
- `jnp.linalg.eigh` not `eig` (symmetric Hessian)
- Silverman's rule for default bandwidth, manual override
- `proj_grad` convergence criterion, not `pts_diff`
- Mass weighting as a per-point factor in every kernel reduction

Note on linear vs log form: Zhang & Chen 2021 prove Q-linear
convergence (Theorem 3.1) for the **linear-density** SCMS update
(Eq 3.10), and CRISPy's production code uses the same linear form
(`scms.py:539-542`, computes `Sigmainv = -Hess/pj + g·gᵀ/pj²` then
`shift0 = G + H·g/pj`). Our log-form choice is a deliberate departure
from both for numerical stability at low density (per Zhang's own
`SCMS_Log_KDE` reference code). Same fixed points, identical behavior
on well-conditioned ridges; just be aware the convergence theorem
technically covers a sibling algorithm.

### 3.2 Module layout

```
scuds2/src/scuds2/
├── __init__.py            # re-exports StreamRidge, from_scfgpu_snap
├── scms.py                # StreamRidge class, fit() loop
├── kde.py                 # KDE interface + PointKDE
├── seeding.py             # seed strategies (v1: "data")
├── bandwidth.py           # Silverman + manual override
├── morphology.py          # gen_test_set, get_stats_orth (from mspy.py)
└── io.py                  # from_scfgpu_snap
scuds2/tests/
├── test_parity.py         # vs. EuDirSCMS reference
└── test_snaps.py          # end-to-end on real scfgpu snaps
```

Target LOC: ~300–400 (more than the 150 in `scfgpu/PROJECT.md` because of
the four hooks; still <1/3 of mspy.py).

### 3.3 Task list

1. **Core SCMS step.** `PointKDE.log_p_grad_hess` + the SCMS inner
   step. `vmap` over seeds; iterate with `lax.fori_loop`. Adopt CRISPy's
   `f_h=5` distance cutoff via `jnp.where(sq < (f_h*h)**2, k, 0.0)` —
   GPU-friendly replacement for a KD-tree, and a validated production
   default. Kernel contributions from points farther than `5h` are zero
   to numerical precision anyway.
2. **Bandwidth.** Silverman for D=2 (`h = σ · N^{-1/6}`); manual override
   accepted as scalar or `(N,)`.
3. **Seeding.** `"data"` strategy with optional `n_seeds` subsample.
4. **Convergence.** Two criteria, both per-seed:
   - Scale-invariant error `||V_⊥ᵀ ∇log p|| / ||∇log p|| < tol`
     (CRISPy `scms.py:555`) — preferred default; bandwidth- and
     density-independent.
   - Percentile-based outer stop: terminate when `converge_frac=99`%
     of seeds are below `tol`, not 100% (CRISPy `scms.py:117, 142`).
     Handles stream-tail seeds that wander indefinitely.
   - Max-iter cap as final fallback.
5. **Output struct.** Dataclass with hook-2.1 fields.
6. **Mode dedup.** Port `EuDirSCMS/Utility_fun.py::Unique_Modes`
   (lines 276–311).
7. **Morphology.** Port `gen_test_set` and `get_stats_orth` from
   `scuds/mspy.py` (the two pieces flagged "KEEP" in `scfgpu/PROJECT.md`).
8. **scfgpu adapter.** `from_scfgpu_snap(path)` — read NPZ, extract
   `pos[:, :2]` and `mass`, construct a `StreamRidge`.
9. **Parity test.** Run JAX SCMS and `EuDirSCMS/SCMS_Log_KDE` on the same
   data; assert ridge points agree to a tight tolerance.
10. **End-to-end test.** Run on a real scfgpu snap; visual + a couple of
    moment-based sanity checks.

### 3.4 Retire

Once Phase 1 lands and parity is confirmed:

- `scuds/mspy.py` (~1200 lines) replaced by ~300–400 lines of JAX.
- The helit C extension is no longer required; the local `scuds/ms_c.c`
  patch can be archived.

---

## 4. Phase 2: extensions (sketch)

Each is independent and can be done in any order after Phase 1. Listed
roughly in increasing implementation cost / research depth.

### 4.1 Density cut  *(implemented 2026-05-20)*
Drop low-density points by density threshold τ. Applied in **two** places, both
optional (default off), as independent knobs:
- **seed-time** (`StreamRidge.fit(seed_density_percentile=, seed_log_density_min=)`):
  evaluate `p̂` at the candidate seeds and drop the low ones *before* SCMS runs.
  This is the speed win — low-density seeds sit on flat regions with a weak
  Hessian eigengap, so they drift instead of converging and waste iterations.
- **output-time** (`filter_ridge(result, density_percentile=, log_density_min=)`):
  filter the converged `RidgeResult` by its `log_density` field (quality).

**τ is a percentile by default** (`*_percentile`, "drop the bottom X%"), with an
absolute escape hatch (`*_log_density_min`). Rationale: our `log_density` is only
defined up to a normalization constant, so an absolute τ is not portable across
bandwidths / N / snapshots — a percentile is scale-invariant. Both may be given
(AND).

Design note: implemented as **orthogonal params**, not the Hook-2.2
`seed_strategy="density_cut"` originally sketched — the cut composes with *any*
base strategy (`"data"`, grids) rather than being a strategy itself.
- Code studied: `dredge/dredge/dredge.py::threshold_function` (RMS auto-τ; a
  future `density_percentile=None` + auto mode could adopt it).

### 4.2 Intensity-weighted / uniform grid seeding
Two strategies. Uniform = mesh over data bounding box (dredge). Density-
weighted = grid (or rejection sample) with probability ∝ `p̂` for non-
square supports.
- API: Hook 2.2 strategies `"uniform_grid"`, `"density_weighted_grid"`.

### 4.3 Image → KDE
**Default approach: trivial pixel-as-weighted-point adapter** (~20 LOC).
For each pixel above an intensity threshold `thres`, emit a weighted
data point with weight = pixel intensity and position = pixel center.
Then run the standard point-based SCMS. CRISPy does this in
`image_ridge_find.image2data` and it works in production on
astronomy-resolution images.
- API: a new function `scuds2.io.from_image(image, thres=...)` that
  returns arrays consumable by `StreamRidge`. No new KDE backend needed.

**v2.1 optimization, only if N pixels >> 1M**: replace the point-based
KDE with FFT-based Gaussian convolution + bicubic interpolation of
derivatives. This is the `GridKDE` backend that hook 2.4 was designed
for; defer until we observe the point-based path is too slow.
- Reference: Steger 1998, "An unbiased detector of curvilinear
  structures" (IEEE PAMI 20.2) — canonical sub-pixel ridge from image
  intensity, uses the convolution-based approach.

### 4.4 Eigenvalue-ratio quality  *(implemented 2026-05-20)*
Ridge strength from the log-Hessian eigenvalues (ascending: `λ_norm = λ[0]` the
most-negative normal-direction curvature, `λ_tang = λ[-1]` the tangential one):

    q = clip(1 − |λ_tang| / |λ_norm|, 0, 1)

q→1 on a clean ridge (tangentially flat, `|λ_tang| << |λ_norm|`), q→0 on an
isotropic mode or flat region (`|λ_tang| ≈ |λ_norm|`). This is a **bounded,
stable reframing** of the original `−λ_min/λ_max` sketch, which is unbounded and
divides by ~0 when `λ_tang → 0` (exactly the ridge case). `ridge_quality(result)`
returns the array; `filter_ridge(result, min_quality=)` cuts on it (absolute
threshold — `q` is already a 0–1 ratio, so no percentile needed). Output-time
only: `q` exists only after convergence. Free given hook 2.1.
- Reference: Eberly 1996, *Ridges in Image and Data Analysis* (Kluwer).
- DisPerSE uses persistence of pair-eigenvalue ratios as a significance
  measure.
- **Doubles as a convergence-proof diagnostic.** Zhang & Chen 2021's
  Theorem 3.1 requires the eigengap condition (A2) `λ_{m+1} < −λ_m` —
  literally the same separation this metric captures. High `q` ⇒ the
  linear-convergence preconditions hold locally; low `q` ⇒ that ridge
  point sits in a region where the proof gives no guarantees.

### 4.5 Skeletonization / connectivity
Turn the converged ridge cloud into polylines; report per-filament
length. **Plan: depend on FilFinder directly** (Koch & Rosolowsky
2015, `pip install fil_finder`). It already provides
`skimage.morphology.skeletonize(method='lee')` wrapped with branch
classification, graph longest-path, and pruning. CRISPy's `pruning/`
subpackage (~2200 LOC) is essentially a re-vendored adaptation of
FilFinder — `pruning/_filfinder_length.py` is verbatim adapted code.
No reason to vendor it ourselves; just import.

Pipeline:
1. Grid the ridge cloud onto a raster (if input was point data).
2. `skimage.morphology.skeletonize(method='lee')` → 1-pixel-wide
   binary skeleton.
3. FilFinder for branch classification, graph longest-path, and
   length computation.

- Reference wiring: `crispy/crispy/pruning/Skeleton.py` shows how
  CRISPy chains these together — useful as a working example.
- Other references:
  - Bonnaire et al. 2020, "T-ReX: a graph-based filament finder",
    arXiv:1912.00732 — alternative graph-based approach if FilFinder
    proves limiting.

### 4.6 Adaptive bandwidth
Two flavours, both fit hook 2.3:

- **Sample-point adaptive (Abramson 1982)**:
  `h_i = h_0 · (p̂(x_i) / g)^{−1/2}`, where `g` is the geometric mean of
  `p̂`. Two-pass.
- **Balloon (Loftsgaarden–Quesenberry 1965)**: `h(x) = k-NN distance at
  x`. One-pass but biased.

- References:
  - Abramson 1982, "On bandwidth variation in kernel estimates", *Annals
    of Statistics* 10(4): 1217–1223.
  - Botev, Grotowski & Kroese 2010, "Kernel density estimation via
    diffusion", *Annals of Statistics* 38(5): 2916–2957 — parameter-free
    bandwidth via PDE; MATLAB and Python ports exist.

### 4.7 Bootstrap uncertainty
Resample data with replacement (or perturb by KDE-fitted noise), refit
SCMS per replicate, build per-seed CI bands. Hook 2.1 also enables a
cheaper Hessian-eigenvalue-based local uncertainty estimate.
- Reference: Chen, Genovese & Wasserman 2015, "Asymptotic theory for
  density ridges", *Annals of Statistics* 43(5): 1896–1928 — gives the
  multiplier bootstrap construction. No public reference code that I'm
  aware of; would be implemented from the paper.
- **Alternative — asymptotic confidence regions (Qiao 2021).** Data-driven
  uncertainty bands derived from the asymptotic theory directly, without the
  resampling cost of the multiplier bootstrap; cleaner than the 2015 bootstrap
  at large N. Consider as the default uncertainty path with the bootstrap as a
  cross-check. Reference: Qiao 2021, *Bernoulli* — asymptotic confidence
  regions for density ridges (exact volume to confirm).

### 4.8 Catastrophe-theoretic / Morse–Smale classification
Classify points in the domain by the local critical structure of `p̂`:
saddles, ridges, ridge-junctions, ridge-ends. Principled framework is the
Morse–Smale complex of the KDE; persistent homology gives a significance
scale.

**Caustic-taxonomy framing.** Tidal debris features *are* catastrophes of the
phase-mixing map, and each Arnold class has a distinct local density profile
and an SCMS-visible signature:

| Tidal feature | Arnold class | Local profile | SCMS signature |
|---|---|---|---|
| Shell edge | A₂ fold | `Δr^(−1/2)` | sharp arc; one dominant normal eigenvalue |
| Umbrella / fan | A₃ cusp | `Δr^(−2/3)` at tip | high-curvature ridge end |
| Stream–stream crossing | D₄ umbilic | (complex) | eigengap closure + tangent incoherence (§4.10) |
| Triple junction | D₅ parabolic umbilic | (complex) | hypothetical |

The bridge to SCMS is concrete: the Lagrangian deformation tensor of the
caustic literature maps to the **Hessian of the log-density** `∇∇ log p̂`
(hook 2.1's `eigvals`/`eigvecs`), and eigenvalue degeneracies of the former
map to **trailing-eigengap closures** of the latter — the same separation the
§4.4 quality metric and Zhang & Chen's eigengap condition (A2) already track.
So the catastrophe class of a ridge point is largely *readable from spectral
output we already emit*; this is post-processing, not new core code.

- **Connection to the science.** Hendel & Johnston 2015 shows debris
  morphology is set by which catastrophe class manifests (`σ_E` vs `σ_L` →
  fold/shell vs non-degenerate stream); the cosmic-web community
  (Feldbrugge–van de Weygaert) independently classifies structure by
  catastrophe class. Unifying the two via the SCMS log-Hessian is, as far as
  we know, an unwritten paper.
- References:
  - Arnold 1990, *Singularities of Caustics and Wave Fronts* — the A/D
    classification.
  - Sanderson & Helmi 2013, MNRAS 435, 378 (arXiv:1308.0006) — shell phase
    space is parabolic about the apocentric edge (the A₂ fold form).
  - Feldbrugge, Hidding & van de Weygaert 2018, MNRAS 481, 4267
    (arXiv:1807.05093) — the caustic-skeleton program for the cosmic web.
  - Sousbie 2011, "The persistent cosmic web and its filamentary
    structure", *MNRAS* 414: 350–383 — DisPerSE algorithm + open-source
    C++ code (verify URL before download; was at IAP).
  - Edelsbrunner & Harer 2010, *Computational Topology: An Introduction*
    (AMS) — persistence theory.
  - Eberly 1996 — catastrophe-theoretic ridge taxonomy.

Most research-flavored of the items; integration depth TBD. The §4.10
crossing work and the §4.4 quality metric are the practical near-term slices
of this.

### 4.9 Local / sparse KDE via spatial binning (performance)

Not a feature — a scaling optimization for the KDE backend (hook 2.4). v1
computes every seed against all `N` data points; the `f_h` mask only *zeroes*
far contributions with `jnp.where`, it does not *skip* the work, so cost stays
`O(T·M·N·D)`.

> **Validated win — elementwise kernel (kde_kernel_lab.py, 2026-06-20).** Before
> the spatial index, a *free* fix: the current `_kde_terms_gaussian` builds the
> Hessian with `einsum("n,ni,nj->ij") + outer + eye`, which vmapped over M seeds
> materialises an `(M,N,D)` block (the reason `seed_batch` exists). Re-expressed
> as fused `(N,)`-reductions for D=2 (3 explicit `sum(k_h4·d_i·d_j)`, no
> einsum/outer/eye — the scfgpu "blockred"/unrolled pattern,
> `scfgpu/.../forces.py:757`), XLA fully fuses it: **f64 parity at machine eps**
> (≤2.7e-15 vs the einsum form), **~12× faster** (26.6→2.2 ms at N=2e5,M=2e3), and
> **~90× less peak memory** (6.46→0.07 GB, *flat in N*). At full N=1e6,M=2e3 the
> einsum form OOMs (15.6 GB) while elementwise runs in 12.6 ms at 0.07 GB — so
> **`seed_batch` is no longer needed for memory**. Fold into `kde.py` behind the
> x64 `test_parity` gate (keep einsum as the general-D fallback; the port is D=2).
> Complementary to the binning below (this cuts intermediate *traffic*; binning
> cuts *FLOPs* `O(N)→O(ρ)`). Same treatment applies to the biweight path's einsum
> and the diagnostics/morphology/geometry passes.

> **Verdict — the spatial index LOSES on the GPU (spatial_kde_lab.py, 2026-06-20).**
> Benchmarked dense-fused vs a best-case neighbour gather (precomputed cKDTree ball
> lists, no grid overhead). At production `f_h=5, h=11`: ρ≈4.2e4 (20% of N, so
> `N/ρ`≈4.8× only — ρ∝N, so this ratio is ~constant in N), and **gather is 5.6×
> SLOWER** (23 ms vs 4 ms) with no memory win — the scattered/uncoalesced `data[idx]`
> reads cost more than the ~5× FLOPs saved, vs the dense kernel's fused coalesced
> stream. Gather only reaches parity-of-speed at `f_h≤3` and edges ahead (1.18×) only
> at `f_h=2`, which *truncates the Gaussian at 2σ* (a different, less accurate KDE).
> And the cKDTree query is a 2.7 s **host** cost that *recurs every iteration* for the
> moving SCMS query. So: **§4.9 spatial binning is a CPU-only idea (it's why helit's
> KD-tree wins on one CPU thread); on GPU keep the dense elementwise kernel.** The
> KD-tree morphology boxes (§4.11, *fixed* queries — one gather, not per-iter) remain
> a separate, still-valid micro-opt.

> **But bin-to-super-particles WINS on the GPU (spatial_kde_lab.py --scan, 2026-06-20).**
> Distinguish *gather* (cell-list, exact, per-iter neighbour query — loses above) from
> *reduce* (bin particles to weighted super-particles, then the **dense** fused kernel
> over the far-fewer cells — CRISPy's "image → weighted points", §4.3). The reduce form
> keeps the GPU-friendly dense kernel and just shrinks N. Measured (cell = h/3,
> mass-weighted centroid): occupied cells **saturate** (50k→976k particles ⇒ only
> 8.8k→26k cells), so grid kernel time is ~constant (~1.3 ms) while dense grows
> linearly — **8.3× faster at N=1e6 and the gap widens with N**. Binning is a 0.8 s
> *one-time* host preprocess (data is static), amortised over all iters/seeds — not the
> per-iter cost that sank the gather. Accuracy: the ridge **normal shifts <0.1° median**
> (p95 <1°) — negligible. **This is the right way to scale to large N**: an opt-in
> approximate accelerator (the exact full-data path stays for the parity gate). Knob is
> the cell size (smaller = more accurate, more cells); h/3 is a good default.
> **Implemented**: `grid.bin_to_super_particles` + `StreamRidge(grid_cell=...)`
> (default `None` = exact). End-to-end on full N=976k, 3000 seeds: fit **62.1 s →
> 0.65 s (~95×)** + 0.8 s one-time bin, *more* converged (1899 vs 1879), ridge normal
> preserved to <0.1°. Grid time is overhead-bound below ~50k cells, so cell size is a
> pure accuracy choice (`spatial_kde_lab.py --scan-cell`). Tests: `tests/test_grid.py`.
> **μ must stay on full data** (`mu_grid_test.py`): the published μ is an *unweighted
> count* statistic, so naive grid-μ is broken (corr 0.035 vs full); mass-weighted
> grid-μ is only a noisy proxy (corr 0.82, per-point scatter 0.042 — global μ_S median
> ok at 0.43 vs 0.42, but the per-point map smears). Production pattern: **ridge-find
> on the grid, measure μ on full data** (cKDTree boxes, as the scripts do).

CRISPy and dredge both avoid this (see
[COMPARISON.md §3.1](COMPARISON.md#31-parallelization--complexity) for the full
parallelization/complexity comparison):

- CRISPy drops data points farther than `f_h·h` from all active walkers
  (`crispy/crispy/scms.py:216`, `wgauss_n_filtered_points`) → effective `N' ≤ N`.
- dredge uses a ball-tree → `O(M·log N)` neighbor queries (2-D haversine only).

**Plan (GPU-friendly analog of CRISPy's filter):** bin data into a uniform grid
with cell size `≈ f_h·h`. Each seed sums only its own cell + the 8 neighbor cells
(2-D). With `≤ρ` points per cell, per-seed cost drops `O(N) → O(ρ)`, i.e. per
iteration `O(M·ρ·D)` instead of `O(M·N·D)`. For a stream of length `L`, width
`w`: `ρ ≈ N·(f_h·h)² / (L·w) << N`.

- **Build**: counting-sort points into cells, `O(N)`; store per-cell start/count.
- **Query**: per seed gather the 3×3 cell block. The ragged result is the
  GPU-awkward part — use a fixed cell capacity `ρ_max` with padding to stay
  `vmap`-able (overflow → larger `ρ_max` or a spill list).
- This is exactly the `GridKDE`/`KDTreeKDE` backend hook 2.4 was designed for;
  the SCMS step is untouched (it still only consumes `log p, ∇log p, H log p`).
- **Defer** until the point-based path is observed too slow (parity-first): the
  e2e at `N=5e4, M=1.5e3` runs in ~12 s, so this is for `N→1e6` or large seed
  sweeps. CRISPy's `f_h` filter is the correctness reference for the cutoff.

**Complementary M-pruning (smaller win):** scuds2 vmaps *all* seeds every
iteration and freezes converged ones (static shapes), wasting compute on the
tail; CRISPy iterates only unconverged walkers (`itermask`). A periodic
*recompaction* — every `K` iters, gather the still-unconverged seeds into a
smaller array and continue — recovers most of this, at the cost of a re-jit per
new shape. Only worth it for tail-heavy runs; `converge_frac` already caps the
global stop.

**Tradeoff:** binning adds bookkeeping and a recompile when `ρ_max` changes, and
pays off only when `N' << N` (localized walkers). On a space-filling
distribution it degrades gracefully to the dense path.

### 4.10 Ridge-direction coherence & stream-crossing handling
Two failure modes SCMS does not handle on its own, both of which bite on
crowded / multi-arm extragalactic debris (shells, umbrellas, leading/trailing
crossings):

- **Direction-field coherence.** Flag ridge points where the local ridge
  tangent (the top `eigvec` from hook 2.1) is incoherent with its neighbours —
  the signature of crossing arms, where walkers otherwise collapse onto the
  crossing point and fuse two features into one. A coherence score over a
  local neighbourhood (variance of tangent orientation, or `1 − |⟨v̂_i·v̂_j⟩|`)
  is cheap given the eigvecs already in the output struct — no spectral redo.
  This is thesis Ch. 5's `φ_r` coherence check.
- **Crossing-aware tracing.** Rather than force one ridge through a junction,
  carry a multi-modal direction prior at each point and split the hypothesis at
  crossings. Transferable framings surveyed cross-field: multi-fiber
  orientation distributions (diffusion-MRI constrained spherical deconvolution),
  particle-filter / sequential-Monte-Carlo tubular tracking (vascular tracing),
  and junction-aware graph extraction (road networks) — all decompose into edge
  + node segments instead of forcing a single spine. Pairs with §4.5 (the
  junction graph *is* the connectivity graph) and §4.8 (a crossing is a D₄
  umbilic).
- **Completeness validation (Qiao & Polonik 2025).** SCMS provably can miss
  whole ridge segments near bifurcations and near-progenitor crowding. Whatever
  crossing handling we add must be checked for *completeness* on synthetic
  debris with known bifurcations — not just for not-fusing-arms. Reference:
  Qiao & Polonik 2025, JMLR 26 (also arXiv:2104.12314).

### 4.11 Orthogonal-series morphology classifier & μ S/N
`morphology.py::get_stats_orth` already returns the per-ridgepoint sin/cos
asymmetry `mu_ratio` of the perpendicular density profile. The full downstream
classifier (the SCUDS μ stage) and — crucially — its *uncertainty* are not yet
built:

- **Optimal Fourier truncation + σ(μ_S).** Use Weinberg (1996)'s
  second-moment-matrix S/N to choose the maximum Fourier term `m` in the
  orthogonal-series fit and to put an error bar on the morphology statistic,
  rather than the fixed `nterms=5` used now. This is the same orthogonal-series
  density-estimator machinery as the SCF expansion (Weinberg: "SCF is a special
  case of an orthogonal series density estimator"), deployed in the
  cross-section plane.
- **Classifier.** Turn the per-point statistics into a debris-vs-smooth /
  shell-vs-stream call — thesis Ch. 5 (automated classifier) and Ch. 4 (the μ
  morphology metric).
- Reference: Weinberg 1996, ApJ 470, 715 (astro-ph/9511121).

### 4.12 Per-filament metrics: widths, lengths, opening angles
Downstream of §4.5's skeletonization. Once the ridge cloud is a set of
polylines, measure per-feature morphology — not just length but perpendicular
**width** (from the cross-section profile, reusing `gen_test_set`) and, for
fanned debris, the **shell / umbrella opening angle**. These are the
individual-merger properties the thesis wants (stream length & width, shell
opening angle) in place of a single global `μ_S`. The opening angle is also the
observable the §4.8 caustic framing predicts (the A₃-cusp umbrella subtense), so
this is where classifier output meets a physical prediction.

### 4.13 Performance: profiling findings, convergence & JIT  *(profiled 2026-06-20, GPU)*

Profiled with `scripts/profile_scms.py` on the RTX 3090 (GPU setup in the
`gpu-sandbox-access` memory; needs `LD_LIBRARY_PATH=/usr/lib/wsl/lib`). Config
`N=1e5, M=2e3, h=11`:

- **The SCMS loop is 93% of run time** (7.35 s of 7.9 s); diagnostics 16 ms,
  morphology 79 ms, one-time compile ~9.6 s.
- **A step is ~100% KDE reduction**; the per-seed `eigh` (2×2) + projection is
  effectively free. Cost = `iters × M × O(N)` — iteration count and `N` are the
  only levers (confirms §4.9; the eigh is not worth optimizing).
- **Convergence is slow but the ridge position stabilizes early.** Only 21% of
  seeds meet `tol=1e-4` by iter 50, 90% only by iter 378 — yet the median ridge
  point is within **0.007 kpc** of its final position by **iter 100** (h=11). The
  last ~280 iters refine `proj_grad` 1e-3→1e-4 while moving points <0.01 kpc.

Two position-safe accelerations (measured; multiplicative with the GPU and §4.9):

1. **Looser `tol` (rtol) — ADOPTED.** `fit()`'s default is now `tol=1e-3` (was 1e-5):
   reaches 90% at iter 221 vs 378 (~1.7×, and more vs the old 1e-5 default) with the
   ridge position already stable to <0.01·h. Tighten (e.g. 1e-5) only for a
   hard-converged ridge. *(Over-relaxation below was declined — overshoot risk.)*
2. **Over-relaxation of the SCMS step — NOTED, NOT adopted.** Scaling the update
   `x += α·proj·ms` with α≈2 (vs 1) reaches 90% at iter 217 (tol=1e-4), or **111**
   combined with tol=1e-3 — **~3.4× fewer iterations** vs baseline — and converges
   *more* seeds (93.8% vs 90.1%) to the same fixed point. Held back: α>1 is an
   overshoot risk needing cross-snapshot validation, and the parity baseline
   (EuDirSCMS) is implicitly α=1, so any knob must default to α=1. Revisit if the
   rtol cut alone is insufficient.

**JIT / batching efficiency (existing path, no algorithm change):**

- **Persistent compilation cache.** The ~9.6 s compile is paid *per process*, so
  every separate `python script.py` invocation eats it (a "short" 17 s run is 9.6 s
  compile + 7.9 s work). Enable `jax_compilation_cache_dir` (env
  `JAX_COMPILATION_CACHE_DIR`) → compiled once to disk, reused across runs until the
  code/shape changes. Highest QoL for the iterative workflow.
- **Pad the ragged final seed-batch.** `fit()` chunks seeds by `seed_batch`; the
  last chunk's different leading dim forces a second `_fit_loop` compile (~9.6 s
  measured). Pad the tail to `seed_batch` (mask dummies) → one compile per fit.
- **JIT the post-loop vmaps.** `_fit_batch`'s diagnostics / morphology / geometry
  vmaps are *not* wrapped in `jax.jit`, so they dispatch op-by-op (no XLA fusion).
  Wrapping each in `jit` fuses them; pairs with batch-padding to keep one shape.
- **Bigger `seed_batch` on GPU.** 256 is conservative for 24 GB; larger batches cut
  the Python-loop count and the number of un-fused post-loop dispatches and raise
  occupancy. Auto-size to a memory budget (`seed_batch ≈ budget/(N·D·k)`).

---

## 5. Reference list (consolidated)

Papers and codebases worth studying. Survey performed 2026-05-16; arXiv
IDs verified inline by search where shown.

### Cloned and analyzed (see COMPARISON.md)
- **EuDirSCMS** — Zhang & Chen 2021,
  [arXiv:2104.14977](https://arxiv.org/abs/2104.14977). The port target.
  `scuds2/EuDirSCMS/`.
- **DREDGE** — Moews et al. 2-D geospatial only.
  [github.com/moews/dredge](https://github.com/moews/dredge).
  `scuds2/dredge/`.
- **scuds / helit** — Tom Haines' C extension. Legacy; to retire.
  `scuds2/scuds/`.
- **CRISPy** —
  [github.com/mcyc/crispy](https://github.com/mcyc/crispy).
  `scuds2/crispy/`. Cloned 2026-05-16, ~3,200 LOC, active. Source of
  the production-validated defaults adopted into §2.1 / §3.3 / §4.3 /
  §4.5 (f_h=5 mask, converge_frac=99, scale-invariant error,
  local_density output, pixel-as-weighted-point image adapter,
  FilFinder-based skeletonization wiring).

### Identified but not cloned (other public SCMS implementations)
- **SCONCE-SCMS** —
  [github.com/zhangyk8/sconce-scms](https://github.com/zhangyk8/sconce-scms).
  Yikun Zhang's sibling to EuDirSCMS for cosmic-web detection on the
  celestial sphere + 3D light cone. Ray-parallel, inactive since 2022.
  Not directly relevant for our D=2 Euclidean port.
- **ProdSCMS** —
  [github.com/zhangyk8/ProdSCMS](https://github.com/zhangyk8/ProdSCMS).
  Product-space SCMS (sphere × ℝ, torus). Algorithmic note: naive SCMS
  fails on product spaces and needs bandwidth-component rescaling +
  step-size η. Not applicable to pure Euclidean.
- **plmr (R)** — function `scms` in CRAN's `plmr` package. Skipped:
  we're going JAX.
- **pcurvepy / prinPy** — classical Hastie '89 principal curves, not
  SCMS. Skip.

### Papers to read for Phase 1
- Ozertem & Erdogmus 2011, "Locally Defined Principal Curves and
  Surfaces", *JMLR* 12: 1249–1286. Original SCMS paper. Operationally
  represented by the EuDirSCMS code already in tree; abstract sufficient.
- Genovese, Perone-Pacifico, Verdinelli & Wasserman 2014,
  "Nonparametric ridge estimation", *Annals of Statistics* 42(4):
  1511–1545.
- Chen, Genovese & Wasserman 2015, "Asymptotic theory for density
  ridges", *Annals of Statistics* 43(5): 1896–1928 (arXiv:1406.5663).
- Zhang & Chen 2021 paper text (PMC9893762 for HTML; code already in
  tree). Linear convergence is Theorem 3.1 (Q-linear under eigengap
  condition A2).

### Papers to read for Phase 2
- Eberly 1996, *Ridges in Image and Data Analysis*, Kluwer.
- Sousbie 2011, "The persistent cosmic web…", *MNRAS* 414: 350–383
  (DisPerSE).
- Bonnaire et al. 2020, "T-ReX: a graph-based filament finder",
  arXiv:1912.00732.
- Koch & Rosolowsky 2015, "FilFinder".
- Steger 1998, "An unbiased detector of curvilinear structures",
  IEEE PAMI 20(2): 113–125.
- Abramson 1982, "On bandwidth variation in kernel estimates", *Annals of
  Statistics* 10(4): 1217–1223.
- Botev, Grotowski & Kroese 2010, "Kernel density estimation via
  diffusion", *Annals of Statistics* 38(5): 2916–2957.
- Edelsbrunner & Harer 2010, *Computational Topology: An Introduction*,
  AMS.
- Weinberg 1996, ApJ 470, 715 (astro-ph/9511121) — second-moment-matrix
  S/N for orthogonal-series truncation (§4.11).
- Qiao 2021, *Bernoulli* — asymptotic confidence regions for density ridges
  (§4.7 uncertainty).
- Arnold 1990, *Singularities of Caustics and Wave Fronts* — A/D catastrophe
  classification (§4.8).
- Sanderson & Helmi 2013, MNRAS 435, 378 (arXiv:1308.0006) — shell phase
  space as an A₂ fold (§4.8).
- Feldbrugge, Hidding & van de Weygaert 2018, MNRAS 481, 4267
  (arXiv:1807.05093) — cosmic-web caustic skeleton (§4.8).

### Alternative / adjacent ridge algorithms (background, not port targets)
- **Qiao & Polonik 2021**, "Algorithms for ridge estimation with
  convergence guarantees", [arXiv:2104.12314](https://arxiv.org/abs/2104.12314).
  Two alternative algorithms with full-ridge-set recovery guarantees.
  No public code. Worth knowing as a fallback direction if SCMS behaves
  badly on stream tails. Their later result (Qiao & Polonik 2025, JMLR 26)
  proves SCMS can *miss whole ridge segments* — the completeness caveat that
  motivates the §4.10 validation.
- **Ghassabeh & Rudzicz 2020**, "Modified Subspace Constrained Mean Shift
  Algorithm", *J. Classification* (Springer). Proposed update-rule
  modification; couldn't verify details in this survey. Pull if optimizing
  the inner loop.

---

## 6. Decisions ledger

- 2026-05-15: Standalone library, not coupled to scfgpu.
- 2026-05-15: Four design hooks adopted (extended output, seeding API,
  array bandwidth, KDE backend interface).
- 2026-05-16: Reference-survey results folded into §4–§5; COMPARISON.md
  corrected re: dredge's `local_inv_cov` (sign-flipped log-Hessian, not
  buggy). No external JAX-native SCMS exists — SCUDS2 would be first.
- 2026-05-16: CRISPy cloned and read end-to-end. Six production-validated
  defaults adopted into §2.1 / §3.3 / §4.3 / §4.5: `f_h=5` mask cutoff,
  `converge_frac=99` percentile stop, scale-invariant convergence error,
  `local_density` in output struct, trivial pixel-as-weighted-point
  adapter as default image input, depend-on-FilFinder for skeletonization.
- Carried from `scfgpu/PROJECT.md`: D=2, d=1 for v1; log-density form;
  Gaussian kernel; mass-weighted.
- 2026-05-19: Phase 1 built and parity-passing (~1e-11 vs `SCMS_Log_KDE`);
  benchmarked at ~35× (f64) / ~350× (f32) over the single-core EuDirSCMS
  reference. Added §4.9 (spatial-binning local KDE) as the deferred large-N
  optimization, and COMPARISON.md §3.1 (parallelization & big-O of all four
  impls; EuDirSCMS measured single-core, CRISPy joblib multi-core, scuds2 GPU).
- 2026-05-27: Reviewed `../Papers/thesis_extensions.md` against the Phase-2
  list. Added §4.10 (ridge-direction coherence & crossing handling, with the
  Qiao & Polonik completeness caveat), §4.11 (orthogonal-series classifier +
  Weinberg S/N), §4.12 (per-filament width/opening-angle metrics); folded
  asymptotic confidence regions into §4.7 and the caustic taxonomy into §4.8;
  noted Modified-SCMS monotone convergence as a §7 open question. Scope call:
  MW/Gaia-specific SCMS variants (metallicity 3rd dim, DirSCMS/SCONCE
  sky-projection, ProdSCMS phase-space, 1-DREAM/LAAT globular-stream benchmark)
  deliberately *not* adopted — SCUDS2 targets extragalactic resolved-halo /
  surface-brightness debris, where they don't apply.

## 7. Open questions

- **Own repo or subdirectory?** Recommend: keep as `scuds2/src/scuds2/`
  next to the reference implementations until Phase 1 passes parity
  tests; promote to its own git repo afterwards.
- **Mode dedup**: hard distance cut (EuDirSCMS) or density-aware
  (DisPerSE-style persistence)? Default to the simple cut for v1; revisit
  with Phase-2 catastrophe work.
- **Image→KDE derivatives**: analytic derivative-of-Gaussian convolutions
  or finite differences on the smoothed grid? Open.
- **Convergence flag granularity**: just `bool`, or `int` with reason
  codes (max-iter, NaN, low-density abort)? Lean toward `int` so we can
  diagnose stream-tail behavior.
- **Monotone convergence?** Optional upgrade: Ghassabeh & Rudzicz 2021's
  Modified SCMS gives a monotone update with a certified stopping rule, vs.
  our empirical scale-invariant `proj_grad` + `converge_frac` stop. Low
  priority — the current criterion parity-passes and shows no pain point;
  revisit only if stream-tail walkers misbehave.
