# Stream/shell asymmetry: choosing μ and knowing its error

How `scuds2` quantifies the across-ridge asymmetry of tidal debris (the
shell-vs-stream "morphology" of [Hendel et al. 2019](ads:2019MNRAS.486.3604H),
arXiv:1811.10613), which metric to carry, and — the part that took the most work —
how to put a trustworthy error bar on it **without resampling**.

The short version: carry the published orthogonal-series μ; its counting error
has a closed form (~free, ~100× cheaper than bootstrap); and the geometry error
(uncertain ridge position and box direction) propagates analytically by a
delta method that we validated against the bootstrap. All of it is JAX-jittable
and runs in the same GPU pass as SCMS.

## The metric μ

At each ridge point the data are rotated into the local frame and a box is cut
(along-ridge `box_para` × across-ridge `box_perp`). The across-ridge coordinate
is rebased to one period, $\phi = \mathrm{perp}\cdot 2\pi/\mathrm{box\_perp}$, and
the orthogonal-series (sine/cosine) coefficients are formed:

$$
a_j = \sum_{\rm box}\cos(j\phi), \qquad b_j = \sum_{\rm box}\sin(j\phi), \qquad j=1\dots m .
$$

The asymmetry is the sine (antisymmetric) fraction of the total amplitude:

$$
\mu = \frac{\sum_j |b_j|}{\sum_j\big(|a_j| + |b_j|\big)} .
$$

This is exactly Eq. 6 of the 2019 paper (amplitudes, **not** power; the $j=0$ mean
term excluded). The per-snapshot statistic is $\mu_S=\mathrm{median}_i\,\mu_i$,
with the shell/stream boundary at $\mu_S\simeq0.275$. Fiducial box is $4h\times2h$
($h$ = KDE bandwidth) with $m=5$.

## Which metric? A bake-off

μ is one of many ways to score asymmetry. We compared rank/non-parametric tests
(signed-rank, folded rank-sum, the Randles triples test), robust moments
(skewness, L-skewness, medcouple), an edge-gradient and a skew-normal GLRT, all
on a common footing: a **sign-flip (reflection) null** gives every statistic a
comparable $z$ = "how many σ of asymmetry above a symmetric profile".

![Asymmetry metrics on synthetic cross-sections — a symmetric stream (all metrics ~0), a sharp cliff shell (everything fires hard, signed-rank strongest at |z|~18), and a rounded inset shell (signal roughly halved but still clear). Plain moment-skewness is the weakest on a sharp edge.](../scripts/figs/asym_controls.png)

A key physical caveat drives the whole error analysis: shells are **not exact
cliffs**, and the SCMS ridge sits slightly **inset** from the density peak. So the
center we measure about is offset from any true symmetry axis. Sweeping that
offset shows the metrics split sharply:

![Metric z vs the center offset from the density peak. The rank tests (solid) swing violently as the center moves; the robust moments (L-skew, medcouple) and μ are nearly flat because they reference the data's own median rather than the chosen center.](../scripts/figs/asym_centering.png)

On **real** shell caustics (a near-radial 5 Gyr SCF run, cross-sections cut across
the apocentric pile-ups) the same ordering holds: rank tests and μ detect
strongly, plain skewness fails on the sharp edge, and a synthetic stream sits at
|z|<2 (no false positives).

![Real shell-edge cross-sections vs a synthetic symmetric reference. The clean r=355 shell shows the classic interior rise → sharp peak → exterior cliff, with the ridge inset interior to the peak.](../scripts/figs/asym_realshells.png)

**Conclusion: carry μ only.** It is the published statistic (continuity with the
$\mu_S\lesssim0.275$ boundary), it is centering-robust, it has a free closed-form
error (below), and — unlike the rank tests (argsort), medcouple ($O(n^2)$+median)
and triples (sampling) — it is natively GPU/`vmap`-friendly. "Use one metric" and
"run on the GPU" are the same decision.

## Counting noise: σ(μ) in closed form

μ is a smooth function of the coefficient vector $C=[a_1\dots a_m,b_1\dots b_m]$,
whose iid-count covariance is $\mathrm{Cov}(C)=\sum_i c_i c_i^\top -
(\sum_i c_i)(\sum_i c_i)^\top/n$. The delta method then gives a one-pass σ:

$$
\sigma^2_{\rm count}(\mu) = g^\top \,\mathrm{Cov}(C)\, g, \qquad
g = \frac{\partial \mu}{\partial C} .
$$

This is the Weinberg ([1996](ads:1996ApJ...470..715W)) second-moment / S/N idea
that the 2019 paper's discussion flagged but never implemented. It agrees with
bootstrap and jackknife, and is ~80–150× cheaper than the bootstrap (it costs
about the same as evaluating μ itself):

![σ(μ) from three estimators at common n: bootstrap ≈ jackknife ≈ the analytic coefficient-covariance form, tightest for the shells where μ is away from 0. Right panel: signed-rank is precise (small relative σ), medcouple is noisy — a precision/robustness trade-off.](../scripts/figs/unc_sigma_estimators.png)

## Geometry error: the parts the counting σ drops

The counting σ holds the box geometry fixed. But the ridge **position** (along the
normal, $\sigma_c$) and the box **direction** (the Hessian eigenvector angle,
$\sigma_\theta$, sharpness set by the eigengap) are themselves uncertain — and a
misaligned or mis-centered box manufactures asymmetry. Decomposing each metric's
geometry σ against its counting σ:

![σ_geometry / σ_counting per metric on real SCMS ridge points. The rank tests are ~1.4× geometry-vs-counting; μ ≈ 0.9; the robust moments ~0.3. Right: μ is flat under box-angle perturbation within ±σ_θ, the rank tests less so.](../scripts/figs/unc_geometry.png)

A gotcha worth recording: $\sigma_c$ must be measured with the **SCMS bandwidth**
$h$. Estimating the ridge position as the argmax of a Scott-rule KDE makes the
mode jumpy on a broad soft-edge profile and inflates $\sigma_c$ ~8× (it briefly
made the rank tests look 6–7× geometry-dominated). With the correct bandwidth
$\sigma_c\approx0.76$ and the geometry term is modest.

## Propagating geometry error without resampling

The expensive way to fold in geometry error is Monte-Carlo: perturb the angle and
center hundreds of times and recompute μ. The efficient way is a **first-order
delta method**, all analytic:

$$
\sigma^2_\mu = \sigma^2_{\rm count} + \Big(\frac{\partial\mu}{\partial\theta}\Big)^2\sigma_\theta^2 + \Big(\frac{\partial\mu}{\partial n}\Big)^2\sigma_c^2 .
$$

Each piece is cheap and resampling-free:

- **Sensitivities** $\partial\mu/\partial\theta$, $\partial\mu/\partial n$ — by
  JAX autodiff of a smooth (logistic) box-mask μ, so the gradient also sees points
  crossing the box edge.
- **$\sigma_\theta$** — eigenvector perturbation theory:
  $\sigma_\theta\approx\sqrt{\mathrm{Var}(v_t^\top\,\delta H\,v_n)}\,/\,\Delta\lambda$,
  the off-diagonal log-Hessian noise over the eigengap.
- **$\sigma_c$** — the 1-D KDE mode-location SE,
  $\sigma_c=\sqrt{\mathrm{Var}(p')/n}\,/\,|p''|$ at the ridge.

Validated against the bootstrap/MC baseline:

![Resampling-free geometry error vs the bootstrap/MC baseline. The analytic σ_θ (perturbation) and σ_center (mode SE) both sit on y=x. The delta-method σ_geom(μ) recovers the right magnitude vs Monte-Carlo and is mildly conservative — expected, since with σ_c < one point-spacing the MC under-samples the box-edge flux that the smooth-mask autodiff captures in expectation.](../scripts/figs/unc_geometry_analytic.png)

So $\sigma_\theta$ and $\sigma_c$ are recovered analytically to within the noise,
and the delta-method propagation brackets the Monte-Carlo result in magnitude. The
linearization is valid precisely because μ is locally smooth in $(\theta, c)$ —
the same reason the rank tests, which are wildly nonlinear in centering, were the
wrong thing to carry.

## Finding the shells in practice (the hard part)

The metric was never the bottleneck — *getting a clean, well-populated cross-section
from a projected snapshot* was. Four lessons, in order of how much they mattered:

**1. Projection geometry dominates.** A near-radial-orbit shell system projects its
shells as *polar caps* seen face-on; the line of sight then integrates through the
cap and **symmetrizes the across-ridge profile**, so μ reads low (~0.2) even on a
genuine shell. A system whose shells lie *in* the projection plane shows the real
edge — μ up to ~0.9. This is an observational caveat for applying the published
$\mu_S\lesssim0.275$ boundary to projected data, not a failure of the method.

![Debris in all three projections + N(r). x-y is face-on (smooth, no shells); x-z / y-z are edge-on (nested shell arcs); N(r) shows the crispest caustics.](../scripts/figs/unc_projections.png)

**2. Don't starve the boxes by subsampling.** SCMS runs on a data subsample for
speed, but if μ is also computed on that subsample the boxes hold only ~hundreds of
points → noisy coefficients and an inflated, `|·|`-kink-biased σ (the n≈200 boxes
read σ ~40–75% high). Compute μ on the **full data** (median box ~$10^4$ points) and
the coefficients are well-determined; the analytic σ then lands where it should.

**3. Seed everywhere, filter the output — not the seeds.** A `seed_density_percentile`
cut starves the faint outer shells of seeds and piles ridges on the bright
pericenter stream. Instead seed broadly and filter the *converged* ridge points by
density + quality (+ exclude the dense core $R\lesssim$ a few × the scale length).

**4. Bandwidth and box size.** h must be large enough to trace coherent arcs (too
small fragments the ridge); the across-ridge box should span the edge but **not the
inter-shell spacing** — too wide and it averages across the edge into the neighbour
shell and dilutes μ (we saw μ fall 0.92→0.72 going from a ~4h to an 8h-wide box).

The product is a ridge map that separates morphology — low-μ along the stream,
high-μ on the shell edges — with significance from the σ machinery:

![Ridge map: ridge points colored by quality / asymmetry μ / significance μ/σ. Low-μ along the central stream, high-μ on the outer shell edges.](../scripts/figs/unc_ridge_map.png)

## Local boxes: KD-tree vs the soft mask

Two ways to restrict a kernel sum to the relevant points, used in different regimes:

- **Soft `f_h` mask** (the SCMS density): form the Gaussian weight for *every* data
  point then zero those beyond $f_h h$ — a **dense** $O(N)$ reduction with fixed
  shapes, so it `vmap`/`jit`s on GPU. The truncation per point is $e^{-f_h^2/2}\approx
  4\times10^{-6}$ at $f_h=5$, so it equals the full sum. Right for the **moving**
  SCMS query (the neighbour set changes every iteration; fixed shapes recompute
  cleanly on-device).
- **KD-tree gather** (the morphology μ): `query_ball_point` returns only the $k$
  points in the box — a **sparse** $O(k)$ sum. Same result, but when $k\ll N$ (a
  local box in a big dataset) it is ~$N/k$ cheaper in both work and memory. Right for
  the **fixed** ridge points (one tree build, one batch of queries).

This is what made full-data boxes feasible: the dense masked μ is $O(M N)$ and its
`vmap` materializes $(\text{chunk}, N, \dots)$ arrays (the OOM); the tree gather is
$O(M k)$ with tiny per-box arrays. Both agree to machine precision where they
overlap; they just organize the work for GPU vs for locality.

## Does the kernel matter? (no)

The 2019 stack used a **tophat (`uniform`)** kernel, not a Gaussian — a natural
suspect. It isn't the lever. A compact **biweight** kernel (the SCMS-compatible
compact choice — Epanechnikov and the tophat have $K''=0$, giving an *isotropic*
interior Hessian and hence no ridge direction; the biweight's $K''=2$ does not)
gives **slightly lower μ and fewer ridge points** than the Gaussian at matched
smoothing, because the Gaussian's tails let more seeds converge onto the faint arcs.

![Gaussian vs compact biweight on the same data/box: comparable μ (Gaussian slightly higher), Gaussian maps more of the arcs.](../scripts/figs/unc_kernel_compare.png)

And the reason is visible directly: at matched smoothing the **KDE density field at a
shell edge is nearly identical** for Gaussian, biweight, and tophat — the 1-D cuts
across the edge lie on top of each other (the tophat only marginally noisier). It is
the **bandwidth (scale)**, not the kernel shape, that sets how the edge is rendered.

![KDE density at a shell edge for Gaussian / biweight / tophat at matched smoothing — the 2-D fields and the 1-D edge cuts are nearly indistinguishable.](../scripts/figs/unc_kernel_density.png)

`kernel="biweight"` is a validated option in `scuds2` (the full suite still passes,
the Gaussian path is untouched), but **Gaussian stays the default**.

**The clincher, from helit's own source.** Reading `helit/ms/mean_shift.c`, the SCMS
routine `manifold()` is *hardwired to the Gaussian kernel* — it calls
`Gaussian.range/norm/weight` directly and never consults `set_kernel(...)`:

```c
float range = Gaussian.range(feats, NULL, quality);
w *= norm * Gaussian.weight(feats, NULL, loc);
```

So the 2019 `do_meanshift(kernel='uniform')` set `uniform` only for the *KDE-density
and mode* methods; the **ridge tracing itself always ran on a Gaussian**. The tophat
was a red herring *in the original code too* — which is exactly why our experiments
above came out a wash.

## The real lever: bandwidth *matched to the sim scale* — plus seeding and filtering

With the kernel ruled out, what actually controls shell tracing is the **effective
resolution relative to the structure being traced**, together with how the seeds are
sown and the output filtered. Reading the H19 paper (§2.2, Fig. 4) against our setup
exposes three differences — and corrects an earlier mistake in this doc.

> ⚠️ **Correction.** An earlier version claimed "smaller $h$ (≈3–4) is the sweet
> spot, doubling μ." **That was wrong** — an artifact of a bad sweep (50k-subsampled
> KDE + a hard `q>0.5 ∧ density>p30` filter). On that sweep small $h$ gave the
> *highest* median μ, but the ridge points were **confetti** (panel A below): at
> small $h$ on sparse data the morphology boxes are nearly empty, and sparse Fourier
> coefficients bias μ **high**. The high-μ "win" was noise, not detection.

**What H19 actually did** (the recipe to match): 5000 random-data seeds on the
**full** snapshot; **$h=2$ kpc with shells at $R\approx30$**, i.e. $h/R\approx0.06$;
box 4h (perp) × 2h (para); and the *only* filter is a central mask ($r<15$ kpc) —
**no quality or density-percentile cut.** Fig. 4 shows the ridge densely and cleanly
tracing the full shell loops.

The three differences, in order of impact:

1. **$h$ must scale with the structure, not be minimized.** The lever is $h/R\approx
   0.06$, *not* small $h$. On the planar test snapshot the shell sits at $R\approx165$,
   so the H19-equivalent bandwidth is $h\approx R/15\approx11$ — **not 3–4.** Larger
   $h$ also averages over the discreteness of a subsampled KDE, removing the noise.
2. **Minimal filtering.** H19 keeps every converged point and masks only the centre.
   The `q>0.5 ∧ density>p30 ∧ R>50` stack we had been using discards most of the
   ridge — a large part of the "bad coverage."
3. **Ample data + enough seeds.** Full/large $N$ for the KDE and ~5000 seeds, not a
   50k subsample with 2500 seeds.

A faithful 3-panel comparison (100k data, 5000 seeds) makes it stark:

![A: h=3, central-mask only — confetti, no shell tracing (median μ 0.50 is noise). B: h=11≈R/15, central-mask only — clean continuous arcs tracing the shells like H19, 4330 pts, median μ 0.41. C: h=11 with the hard q/density filter — coverage halved to 2257 pts.](../scripts/figs/unc_h19_faithful.png)

Panel **B** (h matched to the sim scale, central-mask only) reproduces the H19 Fig. 4
look — continuous arcs, *more* coverage than the small-$h$ panel, and median μ≈0.41 on
real shell points (cf. H19's $\mu_S\approx0.32$ for shells). Panel **A** (small $h$)
is the noise that earlier looked like a μ "win"; panel **C** shows the hard filter
gutting coverage. This — not the metric, the kernel, or the Hessian — is why tracing
lagged the 2019 version. Analysis defaults should set $h\sim R_{\rm shell}/15$ with a
4h×2h box and only a central mask. *(The old `unc_h_sweep.png` / `fig_ridge_map`
small-$h$ defaults are superseded by this.)*

## A genuine (minor) algorithmic difference: log-density vs density Hessian

Both use the **log-density gradient** for the ascent/convergence (the mean-shift
$\mathrm{E}_w[x_i-x] = \nabla\log p$). They differ only in the **Hessian** whose
eigenvectors define the normal subspace. `manifold()` accumulates the
Gaussian-weighted second moment about the current point, which is the **density**
Hessian over $p$:

$$
H_{\rm helit} = \mathrm{E}_w\!\big[(x_i-x)(x_i-x)^\top\big] - I = \nabla^2 p / p ,
$$

whereas scuds2 uses the **log-density** Hessian (Ozertem–Erdogmus, the EuDirSCMS
`SCMS_Log_KDE` form), which is the same thing minus the log-correction:

$$
H_{\rm scuds2} = \nabla^2\log p = \nabla^2 p/p - g\,g^\top .
$$

So helit is *not* log-density in the Hessian — it drops the $-g\,g^\top$ term.
`StreamRidge(hessian="covariance")` selects helit's $\nabla^2 p/p$ form (default
`"logdensity"`).

**Why it changes nothing at the ridge (and it's exact, not an approximation).** The
SCMS ridge condition is that the gradient is orthogonal to the normal subspace,
$V_\perp^\top g = 0$ — at a ridge $g$ lies along the *tangent*. The difference term
then annihilates the normal eigenvector, $(g\,g^\top)v_\perp = g\,(g^\top v_\perp)=0$,
so $H_{\rm cov}v_\perp = H_{\log}v_\perp = \lambda_\perp v_\perp$: **the normal
eigenpair is identical for both Hessians.** ($g\,g^\top$ is positive rank-1 along the
tangent, so it only raises the *tangential* eigenvalue.) It follows that the two
share the same ridge **fixed points** — they differ only off-ridge, in the
convergence path/basins. Note this is *not* "$|g|$ is small" ($g$ can be large along
an arc); it's that $g\,g^\top$ is tangent-aligned.

Empirically: at $h=4$ the two give median μ $0.533$ vs $0.534$ (p90 $0.738$ vs
$0.736$), tracing the same arcs, with only the seed count differing ($986$ vs $918$)
— identical ridges, marginally different convergence basins. A documented option,
not a needed change.

![log-density vs helit-covariance Hessian at h=4 — indistinguishable shell tracing (median μ 0.533 vs 0.534).](../scripts/figs/unc_hessian_compare.png)

**But the *tangential eigenvalue* is not equal**, and that matters downstream. The
identical-normal argument only fixes the normal eigenpair; `g g^T` *raises the
tangential eigenvalue by* `|g|²`. In D=2/d=1 the tangential eigen*vector* (the ridge
direction) is still identical, so direction-based metrics — ridge-coherence /
crossing detection (§4.10), opening angles & filament linking (§4.5, §4.12), the box
orientation — are robust to the choice. But eigen*value*-based metrics —
`ridge_quality` (`1−|λ_tang|/|λ_norm|`), the catastrophe spectrum (§4.8), any
eigenvalue ratio — read that contaminated `λ_tang`, so they should use the
**log-density** Hessian (`∇²log p`, the default), not `covariance`. In D≥3 (d≥2)
`g g^T` can also rotate the tangential eigenvectors within the multi-D tangent
subspace, so log-density is the safe default for *everything* in any higher-D
extension. Hence: keep `hessian="logdensity"` as default; `covariance` is a
tracing-equivalent option only.

## Where this lives

- [`kde.py`](../src/scuds2/kde.py) — `kde_terms(..., kernel=)`: Gaussian (`f_h`-masked)
  and compact `biweight` paths.
- [`morphology.py`](../src/scuds2/morphology.py) — `mu_sigma_box` (jittable μ +
  closed-form counting σ via masked reductions), `mu_geometry_sensitivities`
  (autodiff $\partial\mu/\partial\theta,\ \partial\mu/\partial n$), and
  `geom_sigma_mu` (the analytic geometry σ: $\sigma_\theta$ from the off-diagonal
  log-Hessian noise over the eigengap, $\sigma_c$ from the 1-D mode SE, combined by
  the delta method). The first two match the numpy reference `get_stats_orth` to
  float precision.
- [`scms.py`](../src/scuds2/scms.py) — `StreamRidge.fit(morphology=True)` fuses μ
  and counting σ into the SCMS GPU pass; add `geometry=True` to also populate
  `sigma_mu_geom` (total $= \mathrm{hypot}(\sigma_{\rm count},\sigma_{\rm geom})$).
  `RidgeResult` gains `mu`, `sigma_mu`, `sigma_mu_geom`. `StreamRidge` also takes
  `kernel=` (`gaussian`/`biweight`) and `hessian=` (`logdensity`/`covariance`).
- [`tests/test_morphology.py`](../tests/test_morphology.py) — parity + jit/vmap +
  fit-integration.
- Exploration/validation scripts (not packaged): `scripts/asymmetry_bakeoff.py`
  (the metric bake-off), `scripts/asymmetry_uncertainty.py` (σ studies +
  geometry), `scripts/asymmetry_metrics.py`, `scripts/sim_sources.py`
  (swappable sim via `--sim` / `SCUDS_SIM`, real-SCMS cross-sections).

## Resolved / settled

- **Detection lagging the 2019 stack = mismatched $h$ + over-aggressive filtering +
  subsampling**, not the metric or kernel. Fix: $h\sim R_{\rm shell}/15$ (H19's
  $h/R\approx0.06$), central-mask-only filtering, ample data + ~5000 seeds — the
  bandwidth section. (Small $h$ is *not* the fix; that was a noise artifact.)
- **Kernel shape is not the lever**: helit's `manifold()` is hardwired to Gaussian,
  and compact-vs-Gaussian is a wash in scuds2; the density field at an edge is
  kernel-insensitive at matched bandwidth.
- **The "everything is symmetric" puzzle** was projection (face-on radial shells) +
  box-starving subsampling, not phase mixing or the metric.

## Open threads

- The analytic geometry σ ($\sigma_\theta,\sigma_c$ + delta propagation) is now
  folded into the package as `geom_sigma_mu` / `fit(..., geometry=True)`. Remaining:
  the package box is the masked all-data vmap (O(M·N)); the full-data **KD-tree**
  box from the scripts (O(M·k)) is the scaling win still to port for N≈1e6.
- Counts are **unweighted** (matches the published μ); mass-weighting is a
  one-line change but alters the iid-count covariance behind $\sigma_{\rm count}$.
- The delta method is first-order; on a much sharper-edged system (larger
  $\partial\mu/\partial n$, larger $\sigma_c$) it would need the second-order term
  or a small MC. Background: [Chen, Genovese & Wasserman, *Asymptotic theory for
  density ridges*](arxiv:1406.5663).
- The helit *source* has been read (`~/hobby/helit/ms/`), so the algorithm is
  understood; a full numerical run of the original `ms` on the same snapshot is
  possible but low-priority given the above.
