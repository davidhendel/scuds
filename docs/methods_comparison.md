# scuds vs prior SCMS methods

A *methodological* comparison of scuds against the four reference implementations it
was ported from. [COMPARISON.md](../COMPARISON.md) is the static code analysis (who
does what, where the time goes); this doc is the "what scuds inherits, what it fixes,
and where it differs," with code citations verified against the actual sources under
`~/hobby/refs/`.

> **Naming.** `scuds` is *this* package (the JAX port). **SCUDS2019** is the user's
> 2019 `mspy.py` + patched-`helit` stack (`refs/scuds`) — the legacy method this
> package replaces. They are distinct; "helit" is SCUDS2019's C core.

## The discriminator table

| Property | EuDirSCMS | dredge | helit (SCUDS2019) | CRISPy | **scuds** |
|---|---|---|---|---|---|
| Density form | **log p** (∇log p) | −H log p (local inv-cov) | density (∇p) | −H log p (local inv-cov) | **log p (∇log p)** |
| SCMS Hessian | ∇²log p (keeps −g gᵀ) | ≡ ∇²log p | **∇²p/p (drops −g gᵀ)** | ∇²log p (keeps −g gᵀ) | **∇²log p default; ∇²p/p optional** |
| Kernel | Gaussian (fixed) | Gaussian (fixed) | **Gaussian hardwired in `manifold()`** | Gaussian | **Gaussian + biweight** |
| Spatial | brute force | ball-tree | KD-tree | distance-mask `f_h` | **`f_h` mask + super-particle grid** |
| Input | weighted particles | 2-D lat/lon | 2-D particles (patched) | particles / **image** / weighted | **particles / image / super-particles** |
| Bandwidth | Silverman | mean k-NN dist | user `1/h` (inverse) | user `h` | Silverman / scalar / per-point |
| Convergence | proj_grad or pts_diff | mean update | norm proj_grad | percentile + scale-inv proj_grad | **converge_frac percentile + scale-inv proj_grad** |
| Backend | NumPy | NumPy + sklearn | C extension | NumPy | **JAX (GPU)** |
| Dimensionality | arbitrary D, d | 2-D only | 2-D (patched) | arbitrary D | D=2, d=1 (port scope) |

## 1. The Hessian: scuds uses `g gᵀ` correctly — helit does not

This is the sharpest methodological discriminator. The Ozertem–Erdoğmus log-density
Hessian is

$$\nabla^2\log p = \nabla^2 p / p - g\,g^\top, \qquad g = \nabla\log p,$$

and SCMS projects onto the eigenvectors of *this* matrix.

- **EuDirSCMS keeps the `−g gᵀ` term** — `SCMS_fun.py:312–315` ends the Hessian with
  `- np.dot(Log_grad, Log_grad)`. ✓
- **CRISPy keeps it** — `crispy/scms.py:539` builds `Sigmainv = (−Hess + g gᵀ/pj)/pj`,
  the full log-Hessian. ✓
- **helit drops it** — `mean_shift.c:810–812` accumulates `hess += w·(loc_i·loc_j − δ_ij)/weight`,
  i.e. `E_w[(x_i−x)(x_i−x)ᵀ] − I = ∇²p/p`, with **no** `−g gᵀ`. It uses the *density*
  Hessian for the subspace, not the log-density one.
- **dredge** is algebraically equivalent to the log-Hessian, framed as a sign-flipped
  local inverse covariance (`dredge.py:551`).

**scuds defaults to the full log-density Hessian** (`kde.py`, matching
EuDirSCMS/CRISPy) and offers helit's form as an explicit option,
`StreamRidge(hessian="covariance")`. The two share the same ridge **fixed points** (at
a ridge `g ⊥ normal`, so `g gᵀ` annihilates the normal eigenvector), but `g gᵀ` inflates
the *tangential* eigenvalue — which matters for any eigenvalue-based metric
(`ridge_quality`, catastrophe spectra). See the derivation in
[asymmetry_morphology.md](asymmetry_morphology.md#a-genuine-minor-algorithmic-difference-log-density-vs-density-hessian).

## 2. Log-density (like EuDirSCMS), not linear density (like helit)

scuds ports EuDirSCMS's `SCMS_Log_KDE` — the gradient and Hessian are of `log p`. helit
works in linear density (the raw mean-shift). Both have identical fixed points, but the
log form has better float-tail behaviour at low density (the stream/shell outskirts),
which is exactly where ridge tracing is fragile. dredge and CRISPy also work in the
log-Hessian framing.

## 3. Super-particles ≈ image (like CRISPy)

**Binning particles to a uniform grid — cell centroid + summed mass — *is* pixelisation.**
Each occupied cell is a pixel with an intensity. CRISPy takes image input directly
(`image2data`: pixels → weighted points); scuds goes particles → cells → weighted
points. They produce the *same internal object* (a weighted point set), so scuds exposes
both front doors to one core:

- `StreamRidge(pos, mass, grid_cell="auto")` — particles, optionally binned.
- `StreamRidge.from_image(image, cell)` — pixels → weighted points (CRISPy-style).

This is also scuds's large-N accelerator: the occupied-cell count *saturates* as N grows,
so the SCMS density runs over ~10⁴ cells instead of ~10⁶ particles — ~8× per-step and ~95×
end-to-end at N=10⁶, with the ridge normal preserved to <0.1° (PLAN.md §4.9). μ, an
unweighted count statistic, is measured on the **full data**, not the grid
(`mu_grid_test.py`).

## 4. Spatial: distance-mask + grid (like CRISPy), not a tree (helit/dredge)

helit (KD-tree) and dredge (ball-tree) use spatial *indices* — excellent on a single CPU
thread, where avoiding the O(N) sum is essential. scuds (like CRISPy) uses the `f_h=5`
distance **mask** instead, and adds the super-particle **grid** reduction. We benchmarked
the tree-style neighbour *gather* against the dense fused kernel **on the GPU** and it
**loses 5.6×** at production `f_h` (`spatial_kde_lab.py`): GPU parallelism makes O(N)
cheap, and the scattered gather + per-iteration query cost more than the FLOPs they save.
So the choice is hardware-driven — the tree is right for CPU, the mask+grid for GPU.

## 5. Kernel: Gaussian default + biweight; the tophat was always a red herring

helit's `set_kernel()` lets the *density/mode* methods pick a kernel, but the SCMS
`manifold()` routine is **hardwired to Gaussian** (`mean_shift.c:761`, `Gaussian.range/norm/weight`).
So the 2019 `do_meanshift(kernel='uniform')` never affected ridge tracing. scuds offers
Gaussian (default) and a compact **biweight** (`(1−s)²`, `K''=2` so the log-Hessian stays
anisotropic and SCMS-valid); at matched bandwidth they're indistinguishable
([asymmetry_morphology.md](asymmetry_morphology.md)).

## 6. Bandwidth, convergence, backend

- **Bandwidth**: scuds supports Silverman (matching EuDirSCMS `SCMS_fun.py:288`), a
  scalar, or a per-point `(N,)` array. helit's `set_scale` is an *inverse* bandwidth;
  dredge derives it from mean k-NN distance.
- **Convergence**: scuds uses CRISPy's two ideas — the scale-invariant projected-gradient
  error `‖V⊥ᵀg‖/‖g‖` plus a `converge_frac` percentile outer-stop — rather than dredge's
  mean-update or EuDirSCMS's plain proj_grad.
- **Backend**: scuds is JAX/GPU with a fully-fused elementwise kernel (12× faster, ~90×
  less memory than the einsum form). The references are NumPy (EuDirSCMS, dredge, CRISPy)
  or a single-threaded C extension (helit). Head-to-head, scuds-on-GPU is ~54× faster than
  the helit CPU stack at 10⁵ points (PLAN.md §4.13).

## What scuds takes from each

- **EuDirSCMS** — the port target: log-density `SCMS_Log_KDE`, the full `−g gᵀ` Hessian,
  Silverman bandwidth. It is the parity baseline (`tests/test_parity.py`).
- **CRISPy** — the `f_h=5` mask, `converge_frac` percentile stop, image/weighted-point
  input, and the super-particle reduction.
- **helit** — the covariance-Hessian as an *option* (`hessian="covariance"`), and the
  KD-tree lesson (great on CPU, wrong on GPU). The user's 2019 stack; the thing scuds
  replaces.
- **dredge** — least direct: confirms the local-inverse-covariance framing; its hard 2-D
  haversine wiring isn't relevant here.
