"""Backwards-compat shim: the legacy ``mspy.gen_ms.do_meanshift`` surface on top
of the JAX :class:`~scuds2.scms.StreamRidge`.

The 2019 SCUDS paper (Hendel et al. 2019, MNRAS 486, 3604) drove its ridge
finder through ``gen_ms.do_meanshift`` and read the ridge off attributes named
``rpx``/``rpy`` (coordinates), ``seigval``/``leigval`` (normal/tangential
curvature) and ``seigvec``/``leigvec`` (ridge normal/tangent). The original
NumPy/helit stack is preserved at tag ``v2019-paper`` and branch ``legacy``;
this shim reproduces that calling surface so old analysis scripts keep working
against the new core.

scuds2 eigenpairs are ascending, so index 0 is the most-negative log-Hessian
eigenvalue — the ridge-*normal* direction. (This matches ``morphology.py`` using
``eigvecs[:, :, 0]`` as the normal axis, which in turn matches mspy's
``arctan2(seigvec[0], seigvec[1])``.) That fixes the mapping:

    legacy        scuds2
    rpx, rpy   -> coords[:, 0], coords[:, 1]
    seigval    -> eigvals[:, 0]      (normal curvature)
    leigval    -> eigvals[:, 1]      (tangential)
    seigvec    -> eigvecs[:, :, 0]   (ridge normal)
    leigvec    -> eigvecs[:, :, 1]   (ridge tangent)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scms import RidgeResult, StreamRidge


@dataclass
class LegacyRidge:
    """``mspy.gen_ms``-style view of a :class:`~scuds2.scms.RidgeResult`.

    Attribute names and layout match the legacy SCUDS ridge object so 2019-era
    analysis code (e.g. ``get_stats_orth``) can read it unchanged. ``.result``
    is the full scuds2 ``RidgeResult`` for new code; ``.modepoints`` holds the
    KDE modes when ``do_meanshift(..., do_modes=True)``, else ``None``.
    """

    rpx: np.ndarray
    rpy: np.ndarray
    seigval: np.ndarray
    leigval: np.ndarray
    seigvec: np.ndarray
    leigvec: np.ndarray
    result: RidgeResult
    modepoints: np.ndarray | None = None

    def __len__(self):
        return self.rpx.shape[0]


def _legacy_view(result, modepoints=None):
    """Wrap a ``RidgeResult`` in the legacy attribute layout (see module docstring)."""
    coords = np.asarray(result.coords)
    eigvals = np.asarray(result.eigvals)
    eigvecs = np.asarray(result.eigvecs)
    return LegacyRidge(
        rpx=coords[:, 0],
        rpy=coords[:, 1],
        seigval=eigvals[:, 0],
        leigval=eigvals[:, 1],
        seigvec=eigvecs[:, :, 0],
        leigvec=eigvecs[:, :, 1],
        result=result,
        modepoints=modepoints,
    )


def do_meanshift(x, y, scale=0.5, n_points=100, mass=None, bound_only=False,
                 tub=None, do_modes=False, h=None, f_h=5.0, d=1, key=0,
                 kernel=None, spatial=None, **fit_kw):
    """Legacy ``gen_ms.do_meanshift`` surface on top of ``StreamRidge``.

    x, y: (N,) data coordinates (legacy passed these via ``gen_ms.init``).
    scale: legacy inverse smoothing length; the bandwidth is ``h = 1/scale``
        unless ``h`` is given explicitly.
    n_points: number of random data points to seed from (legacy ``n_points`` ->
        ``n_seeds``); ``>= N`` seeds on every point.
    mass: optional (N,) per-point weights.
    bound_only / tub: keep only ``tub > 0`` rows (the legacy bound-particle
        mask); requires ``tub`` when ``bound_only`` is True.
    do_modes: also return the KDE modes via a second ``d=0`` SCMS pass
        (``LegacyRidge.modepoints``).
    h, f_h, d: forwarded to ``StreamRidge`` (``h`` overrides ``scale``).
    kernel, spatial: legacy helit knobs; accepted and ignored (scuds2 is a
        Gaussian KDE with an ``f_h`` distance mask).
    **fit_kw: forwarded to ``StreamRidge.fit`` (e.g. ``tol``, ``max_iter``).

    Returns a :class:`LegacyRidge`.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    mass_arr = None if mass is None else np.asarray(mass)

    if bound_only:
        if tub is None:
            raise ValueError("bound_only=True requires tub (the unbinding times)")
        keep = np.asarray(tub) > 0
        x, y = x[keep], y[keep]
        if mass_arr is not None:
            mass_arr = mass_arr[keep]

    pos = np.column_stack([x, y])
    if h is None:
        h = 1.0 / scale

    sr = StreamRidge(pos=pos, mass=mass_arr, h=h, f_h=f_h, d=d)
    result = sr.fit(seed_strategy="data", n_seeds=n_points, key=key, **fit_kw)

    modepoints = None
    if do_modes:
        # d=0 projects the full mean-shift vector -> ordinary mean shift to the
        # KDE modes (the legacy ``meanshift.modes`` pass).
        sr_modes = StreamRidge(pos=pos, mass=mass_arr, h=h, f_h=f_h, d=0)
        modes = sr_modes.fit(seed_strategy="data", n_seeds=n_points, key=key, **fit_kw)
        modepoints = np.asarray(modes.coords)

    return _legacy_view(result, modepoints=modepoints)
