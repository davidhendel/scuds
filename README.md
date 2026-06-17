# scuds2

A standalone [JAX](https://github.com/google/jax) implementation of **SCMS**
(subspace-constrained mean shift) for finding the density ridge — the 1-D
"backbone" — of a tidal stream. It runs on GPU and supports per-point mass
weighting, ported from the NumPy references surveyed in
[`COMPARISON.md`](COMPARISON.md).

> **Status: work in progress (Phase 1).** The core ridge finder, parity gate,
> and benchmarks are in place; packaging, docs, and the higher-level analysis
> API are still settling. See [`PLAN.md`](PLAN.md) for the roadmap.

## Install

```bash
pip install -e .            # core (jax + numpy)
pip install -e ".[plot,dev]"  # + matplotlib (scripts) + pytest (tests)
```

## Usage

```python
import numpy as np
from scuds2 import StreamRidge

pos = ...                          # (N, 2) sample positions
sr = StreamRidge(pos=pos, mass=None)   # Silverman bandwidth, CRISPy f_h=5 mask
res = sr.fit(seed_strategy="data")     # RidgeResult
ridge = np.asarray(res.coords)         # ridge points
```

Or build directly from an [`scfgpu`](https://github.com/davidhendel/scfgpu)
snapshot:

```python
from scuds2 import from_scfgpu_snap

sr = from_scfgpu_snap("runs/.../snaps/snap_0100.npz", bound_only=True)
res = sr.fit()
```

Key knobs (`StreamRidge(...)`): `h` bandwidth (None → Silverman, scalar, or
`(N,)`), `f_h` distance cutoff in units of `h` (`inf` disables the mask),
`d` ridge dimension.

## Tests

```bash
pytest
```

The parity test ([`tests/test_parity.py`](tests/test_parity.py)) validates the
JAX port against the
[EuDirSCMS](https://github.com/zhangyk8/EuDirSCMS) NumPy reference. That repo is
third-party and lives outside this tree; point the test at it with

```bash
EUDIRSCMS_PATH=/path/to/EuDirSCMS pytest tests/test_parity.py
```

(it defaults to `~/hobby/refs/EuDirSCMS`). When the reference isn't found, the
parity test **skips** rather than failing.

## Citation

If you use this code, please cite the method paper:

> Hendel et al. 2019, *MNRAS* **486**, 3604 —
> [ADS](https://ui.adsabs.harvard.edu/abs/2019MNRAS.486.3604H/abstract)

## Legacy SCUDS

This repository previously hosted the original NumPy/[helit](https://github.com/thaines/helit)
SCUDS stack (`mspy.py`, `ms_c.c`, …) used in the 2019 paper. That code is
preserved unchanged at:

- tag **`v2019-paper`** — the paper version, and
- branch **`legacy`** — the final Python-3 state of the old stack.

The Python package is named **`scuds2`** (all code does `import scuds2`); only
the repository/remote is reused.

## Migrating from old SCUDS

The old ridge finder ran through `mspy.gen_ms.do_meanshift` and read the ridge
off attributes on that object. [`scuds2.compat`](src/scuds2/compat.py) provides
a drop-in `do_meanshift(x, y, ...)` that returns a `LegacyRidge` exposing those
same attributes on top of a `StreamRidge` fit:

```python
from scuds2 import do_meanshift

lr = do_meanshift(x, y, scale=0.5, n_points=100)   # scale = 1 / bandwidth
lr.rpx, lr.rpy        # ridge coordinates
lr.result             # the full scuds2 RidgeResult for new code
```

scuds2 eigenpairs are **ascending**, so index 0 is the ridge-*normal* direction.
The legacy attributes map onto a `RidgeResult` as:

| legacy attr | scuds2 source | meaning |
|---|---|---|
| `rpx`, `rpy` | `coords[:, 0]`, `coords[:, 1]` | ridge position |
| `seigval` | `eigvals[:, 0]` | normal curvature |
| `leigval` | `eigvals[:, 1]` | tangential curvature |
| `seigvec` | `eigvecs[:, :, 0]` | ridge normal |
| `leigvec` | `eigvecs[:, :, 1]` | ridge tangent |

Notes: `scale` is the legacy *inverse* smoothing length (`h = 1/scale`, unless
`h` is passed explicitly); `bound_only=True` keeps only `tub > 0` rows (pass
`tub`); `do_modes=True` also returns KDE modes (`LegacyRidge.modepoints`); the
old `kernel`/`spatial` knobs are accepted and ignored (scuds2 is a Gaussian KDE
with an `f_h` distance mask).
