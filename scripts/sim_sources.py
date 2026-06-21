"""Swappable simulation + cross-section providers for the asymmetry studies.

Two ways to turn a snapshot into across-ridge cross-sections:

  radial_cross_sections : 1-D radial profiles across the N(r) caustics (no SCMS,
                          robust; good for the sigma studies).
  scms_neighborhoods    : run scuds2 StreamRidge on a 2-D projection of a shell,
                          return per-ridge-point local neighborhoods + geometry
                          (coord, normal angle, eigengap) so a caller can extract
                          the perpendicular cross-section AND perturb the geometry
                          (the "real SCMS input" + geometry-error path).

Change the sim by passing ``sim_path=...`` (a dir of snap_*.npz or a single npz)
or setting the ``SCUDS_SIM`` env var. Everything else is keyword-tunable.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

sys.path.insert(0, "/home/david/hobby/scuds/src")

DEFAULT_SIM = os.environ.get(
    "SCUDS_SIM",
    "/home/david/hobby/projects/shell_resonance/shell_id/runs/stage_c_1m_5gyr/snaps",
)


def resolve_snap(sim_path=None):
    p = sim_path or DEFAULT_SIM
    if os.path.isdir(p):
        snaps = sorted(glob.glob(os.path.join(p, "*.npz")))
        if not snaps:
            raise FileNotFoundError(f"no .npz under {p}")
        return snaps[-1]
    return p


def load_debris(sim_path=None, clip_pct=99.0):
    snap = resolve_snap(sim_path)
    z = np.load(snap, allow_pickle=True)
    unb = ~np.asarray(z["bound"]).astype(bool)
    pos = np.asarray(z["pos"])[unb]
    mass = np.asarray(z["mass"])[unb]
    r = np.linalg.norm(pos, axis=1)
    keep = r < np.percentile(r, clip_pct)
    return pos[keep], mass[keep], os.path.basename(snap)


# --------------------------------------------------------------------------
# radial source
# --------------------------------------------------------------------------
def find_caustics(r, n_edges=4):
    from scipy.signal import find_peaks
    h, edges = np.histogram(r, bins=900, range=(0, np.percentile(r, 98)))
    cen = 0.5 * (edges[1:] + edges[:-1])
    sm = np.convolve(h, np.ones(5) / 5, mode="same")
    peaks, props = find_peaks(sm, prominence=sm.max() * 0.03, distance=18)
    order = peaks[np.argsort(props["prominences"])[::-1]]
    chosen = []
    for p in order:
        rc = cen[p]
        if rc < 30:
            continue
        if all(abs(rc - c) > 0.05 * cen.max() for c in chosen):
            chosen.append(rc)
        if len(chosen) >= n_edges:
            break
    return chosen, cen, h


def radial_cross_sections(sim_path=None, n_shells=2, hw=22.0, min_r=120.0):
    """List of clean outer shell cross-sections {label, r_edge, samples}."""
    pos, _, fname = load_debris(sim_path)
    r = np.linalg.norm(pos, axis=1)
    rs, _, _ = find_caustics(r)
    shells = sorted([x for x in rs if x > min_r])[-n_shells:]
    out = []
    for rc in shells:
        samp = r[np.abs(r - rc) < hw]
        out.append({"label": f"shell r={rc:.0f}", "r_edge": rc, "samples": samp})
    return out, fname


# --------------------------------------------------------------------------
# SCMS source (real ridge input + geometry)
# --------------------------------------------------------------------------
def run_scms(sim_path=None, shell_r=None, proj=(0, 2), hemi=+1, dr=45.0,
             h=15.0, n_data=30000, n_seeds=800, seed=0):
    """Run StreamRidge on one shell's 2-D projection. Returns (res, P, fname).

    Defaults are deliberately modest (n_data=3e4) to keep the
    JAX KDE batch ~tens of MB; bump them if you have memory headroom."""
    from scuds2 import StreamRidge
    pos, mass, fname = load_debris(sim_path)
    r = np.linalg.norm(pos, axis=1)
    if shell_r is None:
        rs, _, _ = find_caustics(r)
        shell_r = max([x for x in rs if x > 120] or rs)
    ax = proj[1]
    sel = (np.abs(r - shell_r) < dr) & (np.sign(pos[:, ax]) == np.sign(hemi))
    P = pos[sel][:, list(proj)]
    W = mass[sel]
    rng = np.random.default_rng(seed)
    if P.shape[0] > n_data:
        idx = rng.choice(P.shape[0], n_data, replace=False)
        P, W = P[idx], W[idx]
    sr = StreamRidge(pos=P, mass=W, h=h, d=1)
    sd = rng.choice(P.shape[0], min(n_seeds, P.shape[0]), replace=False)
    res = sr.fit(seeds=P[sd], tol=1e-4, max_iter=400)
    res.coords.block_until_ready()
    return res, P, shell_r, fname


def scms_neighborhoods(sim_path=None, n_points=12, nb_radius=30.0,
                       min_quality=0.5, **scms_kw):
    """Per-ridge-point neighborhoods for the geometry study.

    Returns (list of dicts, P, shell_r, fname). Each dict:
      coord (2,), theta (normal rotation angle), eigengap, quality, local (k,2).
    ``theta`` matches gen_test_set: arctan2(normal_x, normal_y).
    """
    from scipy.spatial import cKDTree
    from scuds2.scms import ridge_quality
    res, P, shell_r, fname = run_scms(sim_path, **scms_kw)
    coords = np.asarray(res.coords)
    evecs = np.asarray(res.eigvecs)
    evals = np.asarray(res.eigvals)
    q = ridge_quality(res)
    conv = np.asarray(res.converged)
    good = np.where(conv & (q >= min_quality))[0]
    if good.size == 0:
        good = np.argsort(q)[::-1][:n_points]
    # spread picks along the arc by tangential coordinate
    pick = good[np.linspace(0, good.size - 1, min(n_points, good.size)).astype(int)]
    tree = cKDTree(P)
    out = []
    for i in pick:
        c = coords[i]
        normal = evecs[i, :, 0]
        theta = float(np.arctan2(normal[0], normal[1]))
        loc = P[tree.query_ball_point(c, nb_radius)]
        out.append({"coord": c, "theta": theta,
                    "eigengap": float(evals[i, 1] - evals[i, 0]),
                    "quality": float(q[i]), "local": loc})
    return out, P, shell_r, fname


def extract_perp(local, center, theta, box_perp=40.0, box_para=20.0):
    """Rotate local 2-D points into the ridge frame and box-select; return the
    perpendicular (across-ridge) coordinates. Mirrors morphology.gen_test_set but
    takes an explicit angle so the caller can perturb it."""
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    d = (np.asarray(local) - np.asarray(center)) @ rot.T
    along, perp = d[:, 0], d[:, 1]
    sel = ((along > -box_para / 2) & (along < box_para / 2) &
           (perp > -box_perp / 2) & (perp < box_perp / 2))
    return perp[sel]
