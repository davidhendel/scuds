"""scfgpu interop: the one scfgpu-aware adapter (PLAN.md §1).

Knows the scfgpu snapshot NPZ schema and nothing else. Keeping it isolated here
is what lets the rest of scuds2 stay a standalone array-in library.

NPZ schema (scfgpu snaps):
    pos (N,3) f32, vel (N,3), mass (N,) f32, pot/pot_scf/pot_ext (N,),
    bound (N,) bool, scalars: t, step, ru_kpc, mu_msun, tu_myr.
"""

from __future__ import annotations

import numpy as np

from .scms import StreamRidge


def from_scfgpu_snap(path, bound_only=True, subsample=None, seed=0,
                     h=None, f_h=5.0, d=1, **kwargs):
    """Build a ``StreamRidge`` from a scfgpu snapshot NPZ.

    path: path to a ``snap_*.npz``.
    bound_only: keep only gravitationally-bound particles (``bound`` mask).
    subsample: if set and < N, use a random subset of this many data points. Usually
        unnecessary now — ``StreamRidge``'s ``grid_cell="auto"`` bins large snapshots
        to super-particles (the hybrid), which is the principled large-N path.
    seed: RNG seed for the subsample draw.
    h, f_h, d, and any extra kwargs (e.g. ``grid_cell``, ``kernel``) forward to
        ``StreamRidge``.

    Uses the projected x-y plane (``pos[:, :2]``) per the D=2 decision in
    CLAUDE.md / PLAN.md.
    """
    with np.load(path, allow_pickle=True) as snap:
        pos = np.asarray(snap["pos"])
        mass = np.asarray(snap["mass"])
        if bound_only and "bound" in snap.files:
            keep = np.asarray(snap["bound"]).astype(bool)
            pos = pos[keep]
            mass = mass[keep]
    if subsample is not None and subsample < pos.shape[0]:
        rng = np.random.default_rng(seed)
        idx = rng.choice(pos.shape[0], size=int(subsample), replace=False)
        pos = pos[idx]
        mass = mass[idx]
    xy = pos[:, :2]
    return StreamRidge(pos=xy, mass=mass, h=h, f_h=f_h, d=d, **kwargs)
