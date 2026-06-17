# scuds2 Phase-1 build status

**LOOP ENDED 2026-05-19 — ALL DONE CRITERIA MET.** Phase-1 complete: all 11
tasks done, parity PARITY OK (~1e-11), plots in results/, results/PHASE1_REPORT.md
written. Phase-2 intentionally not started. See PHASE1_REPORT.md.

Working state for the autonomous overnight loop. Source of truth for "what's
done / what's next" across wake-ups. Update this file after every task.

**Goal**: complete the Phase-1 parity sprint (PLAN.md §3.3), then harden &
validate. **Do NOT start Phase-2 extensions** (user chose Phase-1-only;
parity-first preference). Stop the loop when §"Done criteria" is met.

## Layout
- `src/scuds2/` — package (bandwidth, kde, seeding, scms, + io/morphology TODO)
- `tests/` — test_parity.py (gate, passing), test_snaps.py (TODO)
- Run tests with: `cd /home/david/hobby/scuds2 && python3 tests/<file>`
  (tests insert `src/` and the reference path onto sys.path themselves)

## Task status (mirror of harness TaskList)
- [x] 1 Core SCMS step + PointKDE        — kde.py, scms.py::_seed_step
- [x] 2 Bandwidth (Silverman + override) — bandwidth.py
- [x] 3 Seeding ("data")                 — seeding.py
- [x] 4 Convergence (scale-inv + frac)   — scms.py::_fit_loop
- [x] 5 Output struct RidgeResult        — scms.py
- [x] 6 Mode dedup (Unique_Modes)        — scms.py::unique_modes (Euclidean cut)
- [x] 7 Morphology (gen_test_set, get_stats_orth) — morphology.py (numpy post-proc; mu_ratio sym<skew verified 0.09<0.14)
- [x] 8 scfgpu adapter from_scfgpu_snap  — io.py (bound_only filter, pos[:,:2])
- [x] 9 Parity test                      — tests/test_parity.py  (max|Δ|≈1e-11, gate 1e-4)
- [x] 10 End-to-end on real snap         — tests/test_snaps.py (unbound debris, conv 0.99, ridge on crest, 12s; StreamRidge.fit(seed_batch=) chunks GPU mem; io subsample=)
- [x] 11 Visual comparison plots         — scripts/make_plots.py -> results/{parity_overlay,e2e_ridge,e2e_quality}.png (verified visually)

## Validated facts (do not re-derive)
- Parity confirmed to ~1e-11 vs EuDirSCMS SCMS_Log_KDE (weighted + unweighted),
  with f_h=inf and x64 enabled. The math in kde.py is exact: scalar-h reduces to
  the reference; ms = h²·g; update x += P·ms; converge on ‖P·g‖/‖g‖.
- f_h mask: parity test sets f_h=inf for exact match. Default f_h=5.0 in
  production drops contributions beyond 5h (≤exp(-12.5)≈4e-6 each).
- NPZ schema (scfgpu snaps): pos (N,3) f32, vel, mass (N,) f32, pot/pot_scf/
  pot_ext (N,), bound (N,) bool, scalars t, step, ru_kpc, mu_msun, tu_myr.
  Adapter: pos[:,:2], mass, optional bound filter. N=1e6 → seed-chunk on GPU.

## Notes for remaining tasks
- T6 dedup: reference Unique_Modes uses directional cosine dist (1-a·b);
  for Euclidean D=2 use a pairwise Euclidean distance cut instead. Keep simple.
- T7 morphology: gen_test_set @ scuds/mspy.py:542, get_stats_orth @ :279/:439.
  Strip C-extension / SCFBI / astropy deps; keep pure-numpy/jax core math.
- T8 adapter: ~10 lines; build a StreamRidge from an NPZ path.
- T10 e2e: 1e6 points won't fit one vmap'd batch on GPU. Either subsample data
  to ~50k AND/OR chunk seeds (process M in batches). Add a chunked fit path if
  needed. Sanity: ridge mass-weighted centroid ≈ data centroid; ridge spread
  perpendicular to stream << parallel. Save a quick PNG to results/ if matplotlib.

## Plotting deliverable (user-requested 2026-05-19)
matplotlib 3.10.8 available (use Agg backend). Produce, into `results/`:
- `parity_overlay.png` — synthetic data (grey) + reference ridge vs JAX ridge
  (two colors/markers); they should sit on top of each other. Include max|Δ|
  in the title.
- `e2e_ridge.png` — real-snap data (subsampled, grey) + recovered ridge points,
  colored by log_density (and/or a second panel colored by proj_grad).
- (optional) `e2e_quality.png` — ridge colored by eigenvalue-ratio q=-λmin/λmax.
Keep a small reusable `scripts/plotting.py` with helpers.

## Done criteria (stop the loop when ALL hold)
1. Tasks 6,7,8,10,11 implemented and their tests/scripts run cleanly.
2. `python3 tests/test_parity.py` still prints PARITY OK (no regression).
3. Plots written to results/ (parity_overlay.png, e2e_ridge.png at minimum).
4. A short results/PHASE1_REPORT.md written: parity numbers, e2e sanity numbers,
   timing, plot filenames, and any caveats.
Then end the loop (omit the ScheduleWakeup) and leave a summary for the user.
```
