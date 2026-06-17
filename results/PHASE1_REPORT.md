# scuds2 Phase-1 report

Phase-1 parity sprint (PLAN.md §3.3) — complete. A standalone JAX SCMS ridge
finder that reproduces the EuDirSCMS reference and runs at scale on real scfgpu
snapshots, with no C dependency.

## What was built

Package `src/scuds2/` (~all of Phase 1, well under the mspy.py line count):

| module          | contents                                                        |
|-----------------|-----------------------------------------------------------------|
| `kde.py`        | Gaussian point-KDE; `kde_terms` returns log p, ∇log p, H log p, mean-shift. `f_h` distance mask (default 5; `inf` = exact). |
| `bandwidth.py`  | Silverman rule + scalar/`(N,)` override (hook 2.3).             |
| `seeding.py`    | `"data"` strategy with optional subsample (hook 2.2).          |
| `scms.py`       | `StreamRidge` + `RidgeResult` (hook 2.1) + `_fit_loop` (lax.while, scale-invariant convergence + `converge_frac` outer stop, hook-2.4 KDE interface) + `unique_modes`. Chunked GPU fit via `fit(seed_batch=)`. |
| `morphology.py` | `gen_test_set`, `get_stats_orth` ported from scuds/mspy.py (numpy post-proc). |
| `io.py`         | `from_scfgpu_snap` adapter (bound filter, `subsample=`).        |

## Parity (the acceptance gate) — PASS

`tests/test_parity.py` vs `EuDirSCMS/WeightedDirSCMS/SCMS_fun.py::SCMS_Log_KDE`,
synthetic noisy sine ridge, f_h=inf, x64, 40 seeds, h=0.3:

| case        | max&#124;Δ&#124; | mean&#124;Δ&#124; | median&#124;Δ&#124; |
|-------------|---------|----------|------------|
| unweighted  | 8.9e-12 | 3.2e-12  | 2.8e-12    |
| weighted    | 1.1e-11 | 3.0e-12  | 2.9e-12    |

Gate was 1e-4; achieved ~1e-11 (limited by x64 round-off, i.e. bit-equivalent).
Visual: `results/parity_overlay.png` — every JAX point sits inside its reference
marker.

Why exact: with scalar h the KDE math reduces to the reference term-for-term
(`ms = h²·∇log p`; update `x += P·ms`; converge on `‖P·∇log p‖`). `eigh` vs the
reference's `eig` is sign-only, and the subspace projection `P=V_⊥V_⊥ᵀ` is
sign-invariant.

## End-to-end on a real snap — PASS

`tests/test_snaps.py` on `run_20260507_145549/snap_0012000.npz`, unbound tidal
debris (the stream), 50k data subsample, 1500 seeds, seed_batch=256, Silverman
h≈19.3, f_h=5, x64 off:

- convergence fraction: **0.99**
- ridge on the density crest: ridge mean log-density −10.379 ≥ seed mean −10.413
- ridge thinner than data: PCA elongation 0.0100 (ridge) vs 0.0124 (data)
- wall time: ~12 s (GPU, includes JIT compile)

Visuals: `results/e2e_ridge.png` (ridge colored by log-density and by convergence
error), `results/e2e_quality.png` (ridge strength −λ_min).

## Benchmark vs the numpy reference — `scripts/benchmark.py`

Same algorithm (we ported `SCMS_Log_KDE`), so apples-to-apples. Identical data /
seeds / bandwidth, `f_h=inf` (exact), a fixed K=20 iterations with early-stop
disabled (equal work per run), M=150 seeds. JAX timed warm (min of 3); compile
reported separately. Device: `cuda:0`.

| N      | numpy ref (s) | scuds2 f32 (s) | speedup | scuds2 f64 (s) | speedup |
|--------|---------------|----------------|---------|----------------|---------|
| 1,000  | 0.75          | 0.015          | 49×     | 0.027          | 28×     |
| 5,000  | 2.64          | 0.054          | 49×     | 0.077          | 34×     |
| 20,000 | 9.59          | 0.031          | 313×    | 0.268          | 36×     |
| 50,000 | 22.8          | 0.066          | 346×    | 0.662          | 35×     |

- **Precision-matched (f64 GPU vs f64 numpy): a steady ~35×.**
- **Practical mode (f32 GPU, what you'd deploy): up to ~350×** at N=50k — f32 is
  ~10× faster than f64 on this GPU, and numpy scales linearly while the GPU
  doesn't saturate until large N (small-N rows are GPU launch-latency bound,
  ~15 ms floor, so the "only 49×" there is tiny absolute time either way).
- **Compile**: one-time ~2–3 s per array shape, amortized over any real run.
- This is M=150 seeds; the real e2e used 1500 seeds (chunked). The reference is
  O(N·M) with a Python loop over seeds, so at 1500 seeds it would be ~10× slower
  again (minutes), while the GPU just needs more seed batches.

Caveat: the reference is honest but unoptimized (recomputes the kernel ~4×/seed,
Python seed loop), so part of the win is "vs the reference as written," not vs a
hand-tuned numpy baseline. The other implementations (CRISPy, dredge) use
different algorithms / spaces (linear-density form, 2-D haversine + balltree) and
aren't apples-to-apples, so they're omitted.

## Caveats / notes for later

- **GPU memory**: per-seed work is O(N) in data points, so a single vmap over
  all seeds costs O(M·N) and overflows at N≈1e6. Use `fit(seed_batch=...)`
  and/or `from_scfgpu_snap(subsample=...)`. No KD-tree yet (hook 2.4 leaves room
  for a `KDTreeKDE`).
- **bound vs unbound**: the adapter defaults to `bound_only=True` (progenitor
  core). For stream-ridge work you want the *unbound* debris — the e2e test
  selects it directly. Consider a population selector on the adapter if this is
  the common case.
- **morphology axis**: `get_stats_orth` takes a per-point axis vector; use the
  ridge-normal eigenvector `RidgeResult.eigvecs[:, :, 0]`. `mu_ratio` rises with
  cross-section asymmetry (verified 0.09 symmetric < 0.14 skewed on synthetic).
- **convergence flag** is bool, not the int reason-code mooted in PLAN §7 — add
  later if stream-tail diagnostics need it.
- **not started (by design)**: Phase-2 extensions (density-cut seeding, grid
  seeding, image→KDE, eigenvalue-ratio quality as a first-class output, adaptive
  bandwidth, bootstrap, skeletonization). Parity-first was the agreed scope.

## How to run

```
cd /home/david/hobby/scuds2
python3 tests/test_parity.py     # PARITY OK
python3 tests/test_snaps.py      # E2E OK
python3 scripts/make_plots.py    # -> results/*.png
```
