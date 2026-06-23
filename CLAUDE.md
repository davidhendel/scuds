# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

`scuds` is the **JAX SCMS (Subspace-Constrained Mean Shift) port**: a standalone library (`src/scuds/`) with tests, a parity gate, and benchmarks, written from four third-party SCMS reference implementations. It targets `D=2, d=1` ridge finding on `scfgpu` stream snapshots (see "Related project").

**Naming**: `scuds` is *this* package. **SCUDS2019** is the user's legacy 2019 `mspy.py` + patched-`helit` stack (at `~/hobby/refs/scuds`) that this package replaces — they are distinct.

The four reference implementations were originally checked out side-by-side inside this tree; they have since been **moved out to `/home/david/hobby/refs/`** (each is its own independent git clone of an external repo, so they don't belong in this repo's history). They remain on disk for comparison and porting:

- `~/hobby/refs/EuDirSCMS/` — Yikun Zhang's NumPy reference (Zhang & Chen 2021, arXiv:2104.14977). Euclidean + directional/sphere SCMS in arbitrary `D`, arbitrary ridge dim `d`. The `WeightedDirSCMS/` subfolder adds per-point weights. **This is the port target and the parity baseline** (the parity test/benchmark locate it via `$EUDIRSCMS_PATH`, defaulting to this path).
- `~/hobby/refs/dredge/` — Ben Moews' single-file library, hard-wired to 2-D lat/lon (haversine), uses sklearn `KernelDensity` + ball-tree.
- `~/hobby/refs/scuds/` (**SCUDS2019**) — the user's older stack: thin Python (`mspy.py`) wrapper around a locally-patched copy of `helit/ms/ms_c.c` (Tom Haines' C extension). Patched to 2-D-only and to emit eigenvectors/eigenvalues alongside ridge points.
- `~/hobby/refs/crispy/` — Mike Chen's CRISPy (Python, ~3,200 LOC, active as of Jan 2025). Multidimensional SCMS with weighted-KDE support, an `f_h=5` distance-mask in place of a KD-tree, percentile-based convergence (`converge_frac=99`), trivial pixel→weighted-point image input, and a FilFinder-vendored skeletonization subpackage. Source of several production-validated defaults adopted into PLAN.md.

## The central documents: COMPARISON.md and PLAN.md

`COMPARISON.md` (at repo root) is the static-analysis artifact: side-by-side feature matrix, hot-loop analysis, recommended port target, file pointers. `PLAN.md` (also at repo root) is the forward plan: packaging decisions (standalone JAX library, no scfgpu dependency), four v1 design hooks, Phase-1 parity sprint, Phase-2 extensions sketch, reference list, decisions ledger. **Read both before recommending changes or porting work** — they capture findings that aren't visible from the code alone (e.g. that the SCUDS2019 (helit) C core's only real algorithmic win over pure NumPy is the KD-tree spatial index; that `dredge`'s `local_inv_cov` is correct but uses the sign-flipped log-Hessian framing; that CRISPy's `f_h=5` mask cleanly replaces the KD-tree on GPU).

Key decisions already recorded at the bottom of COMPARISON.md (and in `scfgpu/PROJECT.md`):

- **Port target**: `~/hobby/refs/EuDirSCMS/WeightedDirSCMS/SCMS_fun.py::SCMS_Log_KDE` (lines 237–343). The log-density form, weighted variant, arbitrary `D`/`d`.
- **2-D, not 3-D.** Despite COMPARISON.md's "scfgpu is 3-D" framing in earlier sections, the actual use case is observations without line-of-sight info, so the JAX port targets `D=2, d=1`.
- **Post-processing, not inline.** SCMS reads saved NPZ snapshots from `scfgpu`'s `runs/.../snaps/`, not the live sim loop.
- **SCUDS2019's `mspy.py`** (`refs/scuds/mspy.py`) **is being retired** (~1200 → ~150 lines). Keep `gen_test_set` (rotated cross-section box) and `get_stats_orth` (sin/cos asymmetry); drop SCFBI readers, `gen_ms`/`sim_ms` duplication, and the C dependency.

If you change anything material about the port plan, update both COMPARISON.md and `scfgpu/PROJECT.md` ("Planned: stream ridge / SCMS analysis" section).

## Conventions

- **Don't edit the upstream third-party code** unless explicitly asked. Each of `EuDirSCMS/`, `dredge/`, `scuds/`, `crispy/` (now under `~/hobby/refs/`) is a separate `.git` checkout from an external repo and is here for reference. The exception is `scuds/ms_c.c`, which already carries the user's local 2-D patch (returning `eigen_vec[i*2+0/1]`, around line 2099) — note this when reading the file.
- **Don't run the reference scripts as a build step.** `Earthquake_Ridges_Org.py` takes >30 min; `Eu_Dir_Ridges.py` and the dredge examples are demo scripts, not tests. The SCUDS2019 stack additionally requires a working `helit` C-extension install plus astropy and transforms3d.
- **File pointers to know by heart** (used repeatedly in the port plan; all under `~/hobby/refs/`):
  - `EuDirSCMS/WeightedDirSCMS/SCMS_fun.py:237-343` — port target `SCMS_Log_KDE`
  - `EuDirSCMS/WeightedDirSCMS/SCMS_fun.py:308-325` — gradient / log-Hessian / projection (the inner SCMS step)
  - `EuDirSCMS/Utility_fun.py:276-311` — `Unique_Modes` (post-hoc dedup)
  - `EuDirSCMS/Eu_Dir_Ridges.py:28-29` and `Earthquake_Ridges_Fast.py:73-77` — canonical call patterns
  - `scuds/mspy.py:200-234` — `do_meanshift` (the legacy API being replaced)
- **Algorithmic notes worth carrying into any port** (per COMPARISON.md §5):
  - Use `jnp.linalg.eigh` (symmetric Hessian), not `eig`. The reference uses `LA.eig` which forces an `argsort` over `Re(w)` — works but wasteful.
  - Prefer the log-density form (`SCMS_Log_KDE`) — better float-tail behavior at low density.
  - Mass weighting is a one-line change: `k = w * exp(...)` with the same `w` factor in every reduction.
  - `proj_grad` convergence (norm of `V_⊥ V_⊥ᵀ ∇log p`) is the right criterion; `pts_diff` and dredge's mean-update both fire too early on stream tails.

## Related project

The actual port lives in `/home/david/hobby/scfgpu` (a sibling working directory, also on the harness's allowed paths). See `scfgpu/PROJECT.md` "Planned: stream ridge / SCMS analysis" for the JAX module sketch (`src/scfgpu/scms.py`, class `StreamRidge`) and bandwidth-handling decisions.
