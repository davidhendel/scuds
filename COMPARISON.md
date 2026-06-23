# SCMS implementations: comparison and porting plan for `scfgpu`

**TL;DR — port from `EuDirSCMS/SCMS_fun.py::SCMS_Log_KDE` (and the weighted variant in `WeightedDirSCMS/SCMS_fun.py::SCMS_Log_KDE`).** It is the only implementation that is (a) D-dimensional, (b) supports arbitrary ridge dimensionality `d` (you want `d=1` for stream backbones in 3-D), (c) has a clean, fully vectorised numpy core that maps almost line-for-line to JAX, and (d) has an explicit weighted-KDE branch needed for the `mass` array in scfgpu snapshots. `dredge` is hard-wired to 2-D geospatial data, slow (Python per-point loop, sklearn ball-tree KDE), and unweighted — but algorithmically correct (`local_inv_cov` computes `−H_log p` in Ozertem–Erdogmus' "local inverse covariance" framing and picks the right eigenvector). SCUDS2019 (the patched `helit` stack at `refs/scuds`) is 2-D-only as patched and is the legacy stack the user wants to retire.

No cross-comparison/benchmark script exists in any of the three repos — `mspy_example.py`, `example_case.ipynb`, `Earthquake_Ridges_Fast.py`, `Eu_Dir_Ridges.py` are independent feature demos.

---

## 1. One-paragraph capsules

**`EuDirSCMS/`** — Yikun Zhang's reference implementation accompanying Zhang & Chen 2021 (arXiv:2104.14977). Pure NumPy. Three "flavours" sit in three files: Euclidean Gaussian-kernel SCMS in `SCMS_fun.py` (`KDE`, `MS_KDE`, `SCMS_KDE`, `SCMS_Log_KDE`), directional/spherical von-Mises SCMS in `DirSCMS_fun.py` (`DirKDE`, `SCMS_DirKDE`, `SCMS_Log_DirKDE`), and a Ray-parallel wrapper in `MS_SCMS_Ray.py`. There is also a `WeightedDirSCMS/` subfolder that adds an `wt=...` argument to all four routines. Works in arbitrary `D` (any embedding dim) with arbitrary ridge order `d` (`SCMS_fun.py:115` signature `SCMS_KDE(..., d=1, ...)`). Dependencies: NumPy + SciPy.special (only for the von-Mises rule-of-thumb). `Earthquake_Ridges_Fast.py:73-77` shows the call pattern: pass mesh points and data to `SCMS_Log_*KDE.remote(...)`.

**`dredge/`** — Ben Moews' single-file library (`dredge/dredge.py`, ~640 lines, one public function `filaments(coordinates, neighbors=10, bandwidth=None, convergence=0.005, percentage=None, metric='haversine'|'euclidean')`). Built explicitly for 2-D lat/lon data; `coordinates` must be `(N,2)` (`dredge.py:604` asserts `coordinates.shape[1] == 2`). KDE done by `sklearn.neighbors.KernelDensity` with a ball-tree; bandwidth defaults to mean k-NN distance (`dredge.py:172`). The mesh is a 2-D uniform random sample bounded by the data extent (`mesh_generation`), thresholded by an RMS density cut (`threshold_function`). Hot loop is `update_function` + `local_inv_cov` (`dredge.py:405-553`). Always projects onto a 1-D ridge — the "cut" is hard-coded to drop only the principal eigenvector (`dredge.py:451`). Dependencies: NumPy, SciPy, scikit-learn.

**SCUDS2019** (`refs/scuds/`) — the user's older stack: `mspy.py` is a thin Python wrapper around the C extension `ms` from Tom Haines' `helit` library, with `ms_c.c` patched locally to emit eigenvectors/eigenvalues alongside the converged ridge points. The hot loop is **entirely in C** (`manifold()` lives in helit's `manifold.c`, called from `ms_c.c:2013`, `2090`, `2177`); `mspy.py` only collects results and computes downstream stream-morphology statistics (Fourier asymmetry, etc., `mspy.py:236-495`). API: `gen_ms.do_meanshift(scale=..., n_points=...)` then `data.rpx, data.rpy, data.seigvec, data.leigvec`. Has a real KD-tree spatial accelerator (helit's `KDTreeType`, `ms_c.c:27`) and multiple kernels (uniform default, gaussian, etc.). **Hard-wired 2-D only after the user's `ms_c.c` patch** (the patch returns `eigen_vec[i*2+0], eigen_vec[i*2+1]`, `ms_c.c:2099-2100`); the upstream helit was n-D. Heavy dependency tail: helit (compiled C), astropy, transforms3d.

**`crispy/`** — Mike Chen's CRISPy (https://github.com/mcyc/crispy), cloned 2026-05-16, ~3,200 LOC across `scms.py` (793, core), `grid_ridge.py` (732, output gridding), `image_ridge_find.py` (404, image input), and a `pruning/` subpackage (~2200, vendored FilFinder). Pure NumPy + `joblib` for CPU parallelism (no GPU). Public API: `scms.find_ridge(X, G, D, h, d, weights=None, converge_frac=99, f_h=5, ...)`. Uses the **local-inverse-covariance framing** (`Sigmainv = -Hess/pj + g·gᵀ/pj²`, `scms.py:539`) like dredge, takes the largest eigenvalues of `Sigmainv` (`scms.py:548`). Several **production-validated defaults worth borrowing** for the JAX port: `f_h=5` distance cutoff in place of a KD-tree (`scms.py:217`), percentile-based outer-stop `converge_frac=99` (`scms.py:117`), scale-invariant convergence error `||V_⊥ᵀ g||/||g||` (`scms.py:555`). Image input is a trivial pixel-above-threshold → weighted-point adapter (`image_ridge_find.image2data`); not FFT-convolution-based. Skeletonization in `pruning/` is essentially FilFinder re-vendored — `pruning/_filfinder_length.py` is verbatim-adapted code. Active as of Jan 2025.

---

## 2. Side-by-side

| feature | `EuDirSCMS` (Eu/`SCMS_fun.py`) | `EuDirSCMS` (Dir/`DirSCMS_fun.py`) | `EuDirSCMS/WeightedDirSCMS/SCMS_fun.py` | `dredge` | SCUDS2019 (`mspy.py` + `ms_c.c`) |
|---|---|---|---|---|---|
| KDE kernel | Gaussian | von-Mises (sphere) | Gaussian, weighted | Gaussian, sklearn `KernelDensity` | uniform default; gaussian, epanechnikov etc. via `set_kernel()` |
| dimensionality | any D | sphere `Ω_{q}` ⊂ ℝ^{q+1} | any D | **2-D only** (asserted) | **2-D only** as patched |
| ridge dim `d` | any (`d=1` default) | any | any | always 1 (eigenvector cut hard-coded) | any in upstream helit; but only 1-D via `manifolds(...,1)` in `mspy.py:225` |
| convergence | `proj_grad` (default) or `pts_diff`, eps=1e-7 (`SCMS_fun.py:140`) | same | same | mean inter-iteration update (`dredge.py:208-210`) | step-size `epsilon=1e-3` in C (`ms_c.c:36`) |
| density estimator | plain O(n·m) sum, no acceleration | plain O(n·m) sum | plain O(n·m) sum | sklearn ball-tree | KD-tree with epsilon-pruning (helit) |
| seeding | user-supplied `mesh_0` (typical: data points themselves, `Eu_Dir_Ridges.py:28` `SCMS_Log_KDE(ring_Eu, ring_Eu, ...)`) | user-supplied | user-supplied | uniform random in bounding box, then RMS-density thresholded | random sample of data points (`mspy.py:224`) |
| weighted points | no | no | **yes**, `wt=(n,)` (`WeightedDirSCMS/SCMS_fun.py:131`) | no | not exposed by `mspy.py` (helit C supports per-point weights via DataMatrix but `mspy` doesn't pass them) |
| auto-bandwidth | Silverman ROT (`SCMS_fun.py:42`) | Garcia-Portugues vMF ROT (`DirSCMS_fun.py:42-53`) | Silverman | mean-distance to k-NN (`dredge.py:170`) | none — user passes `scale` (= 1/h); helit has `loo_nll` for CV-style tuning |
| adaptive bandwidth | no | no | no | no | no |
| code lines | 307 | 482 | 354 | 646 (one file) | 1,181 py + 2,761 C |
| hot loop | vectorised numpy in `SCMS_KDE`/`SCMS_Log_KDE` (one `for i in range(m)` over mesh points, kernel sums vectorised over data) | same shape, vMF kernel | same shape, weighted | python `for i in ridges.shape[0]` calling `update_function` per point (slow) | C `manifold()` with KD-tree pruning |

---

## 3. Where each spends time / where the GPU port lives

In all three the inner kernel is the same SCMS step at each mesh point `x` of shape `(D,)`:

1. compute kernel weights `w_i ∝ exp(-‖x - X_i‖² / 2h²)` over all `n` data points,
2. assemble the gradient `∇p` and Hessian `H` (both reductions over `n`),
3. spectral decomposition of `H` (or of the log-Hessian / local-inverse-covariance), pick `D-d` eigenvectors with smallest eigenvalues → `V_⊥ ∈ ℝ^{D×(D-d)}`,
4. `Δ = V_⊥ V_⊥ᵀ (m(x) − x)` where `m(x) = Σ X_i w_i / Σ w_i`,
5. `x ← x + Δ`; check projected-gradient norm vs eps.

- **`EuDirSCMS`**: hot loop is `SCMS_Log_KDE` lines 268-301 in `SCMS_fun.py`. The arrays in play per iteration are `(x_pts - data) ∈ (n,D)`, kernel weights `(n,)`, `Hess (D,D)`, `V_d (D, D-d)`. The outer `for t`/inner `for i in mesh` loop is the obvious target for `jax.vmap` over the `m` mesh axis with everything inside a `jax.lax.fori_loop` over iterations.
- **`dredge`**: hot loop is `update_function` and `local_inv_cov` in `dredge.py:405-553`, called from a Python `for i in range(ridges.shape[0])` loop in `filaments` (`dredge.py:200`). Same arithmetic per point, but written so each call recomputes `gaussian_kernel(squared_distance, bandwidth)` three separate times (`dredge.py:438, 524, 535`) — reasonable to fold/fix in a port.
- **SCUDS2019**: hot loop is helit's `manifold()` in C, dispatched per mesh point from `MeanShift_manifolds_py` (`ms_c.c:2078-2102`). The KD-tree restricts the per-iteration sum to data points within range of the kernel — that's the only algorithmic win over the pure-numpy pair.
- **`crispy`**: hot loop is `shift_walkers` in `scms.py:446-557` (vectorised numpy with scatter-add via `np.add.at` to accumulate masked contributions), chunked across CPUs via `joblib.Parallel`. The `f_h=5` mask + scatter-add achieves what the KD-tree does in scuds (skip far-away points) without a tree — directly portable to JAX as `jnp.where(sq < (f_h*h)**2, k, 0.0)`.

### 3.1 Parallelization & complexity (measured + analyzed 2026-05-19)

Notation: `M` walkers/seeds, `N` data points, `D` dims, `T` iterations. The core
SCMS step per walker is a reduction over `N`, so the arithmetic is `O(M·N·D)` per
iteration (the Hessian adds a `×D` that is negligible at `D=2`). The
implementations differ in (a) the constant factor, (b) spatial pruning of `N`,
(c) active-set pruning of `M`, and (d) the hardware-parallelism axis.

| impl | per-iter arithmetic | spatial pruning of N | active-set pruning of M | parallelism axis | effective wall / iter |
|---|---|---|---|---|---|
| **EuDirSCMS** | `O(M·N·D)`, ~4× const (recomputes `exp` 4×/walker) | none | converged walkers skipped (`conv_sign`, Python `for i`) | **single core** | `O(M·N·D)` |
| **dredge** | `O(M·logN)` queries + big KDE-eval const, kernel recomputed 3× | **ball-tree** (2-D haversine only) | none | single core (sklearn query) | `O(M·logN·…)` |
| **CRISPy** | `O(M·N)` distance build, then `O(M_t·N'_t·D)` kernel/Hess | **f_h data filter**: drop points >`f_h·h` from *all* active walkers → `N'≤N`; full `M×N` dist built first to decide | **yes** — only walkers with `err>eps` (`itermask`, `scms.py:121`) | **multi-core CPU** — `joblib.Parallel(n_jobs=ncpu)` chunks *walkers* (`scms.py:439`), data shared | `≈ O(M_t·N'_t·D / ncpu)` |
| **scuds (JAX)** | `O(M·N·D)`, single fused `exp` (~4× better const) | none yet (`where`-mask zeroes far points but still computes all `N`) | none (static shapes; converged seeds computed-then-frozen) | **GPU SIMT** — `M×N` products across thousands of lanes; `seed_batch` tiles `M` for memory | `≈ O(M·N·D / P)`, `P≈10³–10⁴` |

**Measured (single-core fact).** EuDirSCMS at `N=5e4, M=150, T=20`: `cpu/wall ≈
1.08`, and runtime is identical with `OPENBLAS_NUM_THREADS` = 1, 8, or 32
(~30.7 s each). Its bottleneck is single-threaded numpy *ufuncs* (`exp`, square,
`sum`), not BLAS; the only BLAS call is a skinny `(D,N)·(N,D)→(D,D)` gemm that
OpenBLAS runs on ~1 thread. So it cannot use more cores without code changes
(the natural one being to parallelize the independent walker loop).

**Takeaways.** EuDirSCMS is the single-core baseline. CRISPy is the fast CPU
option — it prunes `N` (spatial filter), prunes `M` (active set), *and*
parallelizes walkers over cores. scuds trades CRISPy's algorithmic pruning for
raw GPU width: identical `O(M·N·D)` work but `P≈10³–10⁴` wide. Benchmark
(`scripts/benchmark.py`, `f_h=inf`, exact): scuds over the EuDirSCMS reference
at `N=5e4, M=150` is **~35× (f64 GPU, precision-matched)** and **~350× (f32 GPU,
deployment mode)**. A CRISPy-style multi-core EuDirSCMS would land near the
f64-GPU figure (`~ncpu×`), still short of f32-GPU. The residual scuds-vs-CRISPy
gap is *algorithmic* — CRISPy's `N' << N` on localized streams, which raw GPU
width doesn't replicate. Closing it is the spatial-binning plan in **PLAN.md §4.9**.

---

## 4. Suitability for `scfgpu` snapshots (3-D, 1e4–1e5 particles, anisotropic streams, mass-weighted)

|  | `EuDirSCMS` Eu | `EuDirSCMS` Dir | `EuDirSCMS/WeightedDirSCMS` | `dredge` | `scuds` | `crispy` |
|---|---|---|---|---|---|---|
| 1-D ridge in 3-D | yes (`d=1`, `D=3`) | no — operates on `Ω_2` (sphere) | yes | **no** (2-D only) | **no** (2-D only as patched) | yes (any D, `d` param) |
| mass-weighted KDE | no | no | **yes** (`wt=mass`) | no | no (would need to repatch C) | **yes** (`weights=` arg) |
| auto-bandwidth | Silverman | vMF ROT | Silverman | k-NN mean | none | none (user supplies `h`) |
| adaptive bandwidth | no | no | no | no | no | no |

Stream backbones are 1-D filaments embedded in 3-D Euclidean space, so the directional/sphere variant is the wrong geometry. The Weighted Euclidean variant is the only one that handles both `d=1`, `D=3` and a `mass` weight in one call.

---

## 5. Concrete JAX port plan

**Base:** `EuDirSCMS/WeightedDirSCMS/SCMS_fun.py::SCMS_Log_KDE` (lines 237-343) — the log-density form is numerically better-behaved and is what the EuDirSCMS examples use in practice.

**Functions / lines to port:**

| reference | what it is |
|---|---|
| `SCMS_fun.py:42` (Silverman) and `WeightedDirSCMS/SCMS_fun.py:181` | bandwidth ROT — one-liner, port verbatim |
| `WeightedDirSCMS/SCMS_fun.py:308-310` | `Grad`, `Log_grad` (gradient of log-density) |
| `WeightedDirSCMS/SCMS_fun.py:312-315` | `Log_Hess` (Hessian of log-density: `H/p − I/h² − ∇log p · ∇log pᵀ`) |
| `WeightedDirSCMS/SCMS_fun.py:317-319` | `eig`/`argsort`/`V_d` |
| `WeightedDirSCMS/SCMS_fun.py:321-322` | mean-shift vector `m(x) − x` |
| `WeightedDirSCMS/SCMS_fun.py:324-325` | `SCMS_grad`, `SCMS_v` (V_⊥ V_⊥ᵀ projection) |
| `WeightedDirSCMS/SCMS_fun.py:194-202` (outer loop) and `:329-334` (stop) | iteration & convergence |
| `Utility_fun.py:276` `Unique_Modes` | post-hoc dedup of converged ridge points |

**Rough JAX shape:**

```python
# data: (n, D), masses: (n,), mesh: (m, D), h: float, d: int (= 1 for streams)
def step(x, data, w):                       # x: (D,)
    diff = x - data                         # (n, D)
    sq   = jnp.sum((diff/h)**2, axis=1)     # (n,)
    k    = w * jnp.exp(-0.5 * sq)           # (n,)
    Z    = jnp.sum(k)
    grad = -jnp.sum(k[:,None] * diff, 0) / (h**2 * Z)         # log-density grad
    H    = jnp.einsum('n,ni,nj->ij', k, diff, diff) / (h**4 * Z) \
           - jnp.eye(D)/h**2 - jnp.outer(grad, grad)
    w_, V = jnp.linalg.eigh(H)              # symmetric Hessian -> use eigh, NOT eig
    V_perp = V[:, :D-d]                     # smallest D-d eigenvectors
    P  = V_perp @ V_perp.T
    ms = (data.T @ k)/Z - x                 # mean-shift vector
    return x + P @ ms, jnp.linalg.norm(P @ grad)

step_v = jax.vmap(step, in_axes=(0, None, None))   # batch over mesh points
@jax.jit
def scms(mesh, data, w, n_iter):
    return jax.lax.fori_loop(0, n_iter, lambda _, m: step_v(m, data, w)[0], mesh)
```

Algorithmic improvements over a literal port (worth doing while you're already rewriting):

1. **Use `jnp.linalg.eigh`, not `eig`.** The Hessian/log-Hessian is symmetric. The reference code calls `LA.eig` (`SCMS_fun.py:181`, `:281`), which returns complex eigenvalues for symmetric input and forces `argsort` over `Re(w)` — fine but wasteful. `eigh` is faster, real, and stable.
2. **Log-density form**, as in `SCMS_Log_KDE` — avoids the `(2π)^{D/2} h^D` normalisation factor canceling at float-tail and is empirically better behaved at low density. The Zhang examples already prefer it.
3. **Mini-batch the data axis** with `jax.lax.scan` only if `n > ~10⁵`. For 10⁴–10⁵ × 10⁴–10⁵ mesh × `D=3`, the full `(m,n,D)` tensor is fine on a GPU (e.g. m=n=1e5, D=3 → ~30 GB of float32 if instantiated; do *not* materialise — use `jnp.einsum('n,ni,nj->ij', k, diff, diff)` per mesh point inside `vmap` so only `(n,D)` is alive at once).
4. **Bandwidth schedule**: starting with `h ~ 2×Silverman` then halving over outer iterations gives smoother convergence on noisy snapshots; cheap to add as a `lax.fori_loop` carry.
5. **Mass weighting**: the only difference vs. unweighted is `k = w * exp(...)` and the same `w` factor in every reduction (`WeightedDirSCMS/SCMS_fun.py:308, 313, 321`). One-line change; just pass `masses / masses.sum()` as `w`.
6. **Seeding**: the EuDirSCMS examples seed with the data points themselves (`Eu_Dir_Ridges.py:28-29`). For 1e5-particle snaps that's a lot of mesh points; subsample (a few × 10³ random seeds) — `mspy.py:224` already does exactly this.
7. **Convergence criterion**: `proj_grad` (norm of `V_⊥ V_⊥ᵀ ∇log p`) is the right one; the `pts_diff` option in EuDirSCMS and dredge's "mean update" criterion both fire too early for stream-tail particles.

---

## 6. Migration off the SCUDS2019 (helit) C core

What the C actually does that `mspy.py` doesn't:

| C-only feature | comment for the port |
|---|---|
| KD-tree spatial index (`KDTreeType`, `ms_c.c:27`) with epsilon-pruning of distant data points | This is the only real algorithmic win. On GPU you mostly don't need it: 1e5 × 1e5 broadcast multiplies inside `vmap` are fine on an A100/H100. If `n` grows to 1e6+, add an `epsilon`-radius mask via `jnp.where(sq < r², k, 0.0)` — same effect, no tree. |
| Multiple kernel choices (uniform/Epanechnikov/gaussian/...) selectable at runtime | scfgpu data is smooth, Gaussian is right; not worth porting the kernel registry. |
| In-C convergence loop with `epsilon=1e-3` step-size criterion (`ms_c.c:36`, `:1540`, `:2013`) | Replace by `jax.lax.fori_loop` + `lax.cond` on projected-gradient norm. |
| The user's local patch returning `eigen_vec[i*2+0], eigen_vec[i*2+1]` (`ms_c.c:2099-2100`) so Python can plot principal directions | Trivially replicated — `eigh` already returns the full eigen-decomposition. |
| `loo_nll` for leave-one-out bandwidth selection (`ms_c.c:2626`) | Useful but not used in `mspy.py`. Reimplement as a small jitted scan if needed. |
| `cluster()`/`assign_cluster()` for mode merging (`ms_c.c:1732`) | The user's pipeline uses `manifolds()` not `cluster()`, so unneeded. |

So: the C buys a KD-tree and a small handful of kernels. On GPU at the 1e4–1e5 scale you lose nothing important by dropping it. The `mspy.py` downstream stream-morphology stats (`get_stats_orth`, `get_stats_fourier`, `gen_test_set`) are pure Python and trivial to keep — they take the ridge points as input, not the SCMS internals.

---

## File-pointer quick index

- Recommended port target: `/home/david/hobby/scuds/EuDirSCMS/WeightedDirSCMS/SCMS_fun.py` (lines 237-343, function `SCMS_Log_KDE`).
- Unweighted equivalent: `/home/david/hobby/scuds/EuDirSCMS/SCMS_fun.py` (lines 211-307).
- Mode-deduplication helper: `/home/david/hobby/scuds/EuDirSCMS/Utility_fun.py` (lines 276-311, `Unique_Modes`).
- Example call patterns to mirror: `/home/david/hobby/scuds/EuDirSCMS/Eu_Dir_Ridges.py:28-29`, `/home/david/hobby/scuds/EuDirSCMS/Earthquake_Ridges_Fast.py:73-77`.
- Ignore for the JAX port: `/home/david/hobby/scuds/dredge/dredge/dredge.py`. 2-D only, unweighted, Python per-point loop. Note: the `local_inv_cov` arithmetic *is* correct — it computes `−H_log p` (sign-flipped log-Hessian) and the `[:, 1:]` cut on `eigen_vectors` picks the most-negative log-Hess eigenvalue, equivalent to EuDirSCMS' `argsort(w)[:D-d]`. Earlier draft of this doc called it buggy; that was wrong (re-derived 2026-05-16).
- Production-default reference: `/home/david/hobby/scuds/crispy/crispy/scms.py`. Borrow the `f_h=5` mask cutoff (line 217), `converge_frac=99` percentile outer stop (line 117), and scale-invariant `||V_⊥ᵀ g||/||g||` convergence error (line 555). Skeletonization in `/home/david/hobby/scuds/crispy/crispy/pruning/Skeleton.py` is the wiring example for FilFinder-based length analysis.
- Retire: `/home/david/hobby/scuds/scuds/ms_c.c` and the helit dependency, once the JAX port handles 3-D and per-particle weights (which the patched C does not).

---

## Decisions (recorded after review of `scuds/mspy.py`)

- **2-D, not 3-D.**  Despite this report's "scfgpu is 3-D" framing, the
  intended use case is real or simulated *observations* without
  line-of-sight information, so the JAX port targets `D=2, d=1`.
- **Post-processing, not inline with the SCF run loop.**  SCMS reads the
  saved NPZ snaps from `runs/.../snaps/`.  Inline options were considered
  and shelved — see the "Inline option" subsection in
  `/home/david/hobby/scfgpu/PROJECT.md` for the reasoning.
- **`scuds/mspy.py` simplification roadmap** (1200 → ~150 lines): drop the
  SCFBI readers, `gen_ms` / `sim_ms` duplication, deprecated cruft, and the
  C dependency; keep `gen_test_set` (rotated cross-section box) and
  `get_stats_orth` (sin/cos asymmetry).  See PROJECT.md "Planned: stream
  ridge / SCMS analysis" for the module sketch and bandwidth choices.
