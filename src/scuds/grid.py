"""Spatial reduction: bin particles to weighted super-particles (PLAN.md §4.9).

A *one-time* preprocess that replaces N particles with the occupied cells of a
uniform grid, each cell a mass-weighted centroid carrying the cell's summed mass.
The KDE over these super-particles approximates the full-data KDE (density-exact at
scales >> the cell), but the SCMS loop / diagnostics then run the dense fused kernel
over far fewer points.

This is the GPU-right spatial optimization: a cell-list *gather* loses on GPU
(scattered reads + a per-iteration neighbour query), but binning is paid once and
keeps the dense kernel. Measured on a stream snapshot (`spatial_kde_lab.py --scan`):
occupied cells *saturate* as N grows, so the per-step kernel cost is ~constant in N
while dense grows linearly — ~8× faster at N=1e6 (gap widens with N). At cell = h/3
the ridge normal shifts <0.1° (median); h/3 is the recommended default.
"""
from __future__ import annotations

import numpy as np


def bin_to_super_particles(pos, mass, cell):
    """Bin ``pos``/``mass`` into uniform cells of side ``cell``.

    Returns ``(centers, weights)`` over the *occupied* cells only: ``centers`` are
    mass-weighted centroids (preserving each cell's first moment), ``weights`` the
    summed mass. Reduces ``N`` to the number of occupied cells. ``cell`` is an
    absolute size in position units — use ``≈ h/3`` (a third of the bandwidth).
    """
    pos = np.asarray(pos)
    mass = np.ones(pos.shape[0]) if mass is None else np.asarray(mass)
    D = pos.shape[1]
    ij = np.floor((pos - pos.min(0)) / cell).astype(np.int64)
    _, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.ravel()
    M = int(inv.max()) + 1
    wsum = np.zeros(M)
    np.add.at(wsum, inv, mass)
    centers = np.empty((M, D))
    for k in range(D):
        acc = np.zeros(M)
        np.add.at(acc, inv, pos[:, k] * mass)
        centers[:, k] = acc / wsum
    return centers.astype(pos.dtype), wsum.astype(mass.dtype)
