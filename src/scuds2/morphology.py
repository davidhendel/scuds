"""Ridge morphology: the two pieces kept from the legacy ``scuds/mspy.py``
(flagged KEEP in scfgpu/PROJECT.md), ported to plain numpy post-processing on a
``RidgeResult`` + the original data — no C extension, no SCFBI, no astropy.

- ``gen_test_set``: rotate the data into the local ridge frame at one ridge
  point and select a box around it (along-ridge ``box_para`` × across ``box_perp``).
- ``get_stats_orth``: per ridge point, measure the sin/cos asymmetry of the
  across-stream cross-section profile (``mu_ratio`` — high = asymmetric).

Reference: ``scuds/mspy.py`` ``gen_test_set`` (line 542) and ``get_stats_orth``
(line 279). The legacy code rotates by the stored ridge eigenvector
``theta = arctan2(v0, v1)``; here the caller passes that axis vector explicitly
(use the ridge-normal eigenvector, ``RidgeResult.eigvecs[..., 0]``).
"""

from __future__ import annotations

import numpy as np


def gen_test_set(pos, center, axis_vec, box_perp=8.0, box_para=4.0):
    """Data points near one ridge point, rotated into its local frame.

    pos:      (N, 2) data positions.
    center:   (2,) the ridge-point coordinate.
    axis_vec: (2,) local ridge axis (the eigenvector); rotation is
              ``theta = arctan2(axis_vec[0], axis_vec[1])`` to match mspy.
    box_para: full along-ridge box width (selects on rotated x).
    box_perp: full across-ridge box width (selects on rotated y).

    Returns ``(along, perp)``: rotated coordinates of the selected points.
    """
    pos = np.asarray(pos)
    theta = np.arctan2(axis_vec[0], axis_vec[1])
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    d = pos - np.asarray(center)                      # (N, 2)
    rd = d @ rot.T                                     # rotate each row
    along, perp = rd[:, 0], rd[:, 1]
    sel = ((along > -box_para / 2.0) & (along < box_para / 2.0) &
           (perp > -box_perp / 2.0) & (perp < box_perp / 2.0))
    return along[sel], perp[sel]


def _orth_asymmetry(perp, nterms=5, box_perp=8.0):
    """sin/cos asymmetry of a 1-D cross-section profile (mspy get_stats_orth)."""
    rebase = perp * (2.0 * np.pi / box_perp)           # box -> one full period
    j = np.arange(1, nterms + 1)[:, None]              # (nterms, 1)
    aj = np.sum(np.cos(j * rebase[None, :]), axis=1)   # cosine (symmetric) terms
    bj = np.sum(np.sin(j * rebase[None, :]), axis=1)   # sine (asymmetric) terms
    mag_sym = np.sum(np.abs(aj))
    mag_asym = np.sum(np.abs(bj))
    mag_tot = mag_sym + mag_asym
    mu = mag_asym / mag_tot if mag_tot > 0 else np.nan
    return mag_sym, mag_asym, mu


def get_stats_orth(ridge_coords, ridge_axes, pos, nterms=5,
                   box_perp=8.0, box_para=4.0, min_pts=5):
    """Per-ridge-point cross-section asymmetry statistics.

    ridge_coords: (M, 2) ridge positions (e.g. ``RidgeResult.coords``).
    ridge_axes:   (M, 2) per-point local axis vectors (e.g. the ridge-normal
                  eigenvector ``RidgeResult.eigvecs[:, :, 0]``).
    pos:          (N, 2) original data positions.

    Returns a dict with arrays ``indexes, mag_sym, mag_asym, mag_tot, mu_ratio``
    (one entry per ridge point that had >= ``min_pts`` data points in its box)
    plus scalar ``mean_morph`` / ``median_morph``.
    """
    ridge_coords = np.asarray(ridge_coords)
    ridge_axes = np.asarray(ridge_axes)
    pos = np.asarray(pos)

    idx, sym, asym, tot, mu = [], [], [], [], []
    for i in range(ridge_coords.shape[0]):
        _, perp = gen_test_set(pos, ridge_coords[i], ridge_axes[i],
                               box_perp=box_perp, box_para=box_para)
        if perp.size < min_pts:
            continue
        s, a, m = _orth_asymmetry(perp, nterms=nterms, box_perp=box_perp)
        idx.append(i)
        sym.append(s)
        asym.append(a)
        tot.append(s + a)
        mu.append(m)

    mu = np.array(mu)
    return {
        "indexes": np.array(idx, dtype=int),
        "mag_sym": np.array(sym),
        "mag_asym": np.array(asym),
        "mag_tot": np.array(tot),
        "mu_ratio": mu,
        "mean_morph": float(np.nanmean(mu)) if mu.size else np.nan,
        "median_morph": float(np.nanmedian(mu)) if mu.size else np.nan,
    }
