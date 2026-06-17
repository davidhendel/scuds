"""Bandwidth selection for the point KDE.

Silverman's rule of thumb (the same form used by the EuDirSCMS reference,
SCMS_fun.py:288) plus a manual override that accepts either a scalar or a
per-point ``(N,)`` array (design hook 2.3 in PLAN.md).
"""

from __future__ import annotations

import jax.numpy as jnp


def silverman(data: jnp.ndarray) -> jnp.ndarray:
    """Silverman's rule-of-thumb bandwidth for a Gaussian kernel.

    Matches EuDirSCMS ``SCMS_fun.py:288``:

        h = (4/(D+2))^(1/(D+4)) * n^(-1/(D+4)) * mean(std(data, axis=0))

    data: (N, D) array. Returns a scalar bandwidth.
    """
    data = jnp.asarray(data)
    n, d = data.shape
    factor = (4.0 / (d + 2.0)) ** (1.0 / (d + 4.0))
    return factor * (n ** (-1.0 / (d + 4.0))) * jnp.mean(jnp.std(data, axis=0))


def resolve_bandwidth(h, data: jnp.ndarray) -> jnp.ndarray:
    """Normalize a user-supplied bandwidth into a usable array/scalar.

    - ``h is None``      -> Silverman scalar.
    - scalar             -> returned as a 0-d array.
    - ``(N,)`` array     -> per-data-point bandwidth, returned as ``(N,)``.

    The KDE broadcasts the result against ``data`` of shape ``(N, D)``, so a
    per-point bandwidth must match ``data.shape[0]``.
    """
    if h is None:
        return silverman(data)
    h = jnp.asarray(h, dtype=data.dtype)
    if h.ndim == 0:
        return h
    if h.ndim == 1:
        if h.shape[0] != data.shape[0]:
            raise ValueError(
                f"per-point bandwidth has shape {h.shape}, expected "
                f"({data.shape[0]},) to match data points"
            )
        return h
    raise ValueError(f"bandwidth must be scalar or 1-D, got shape {h.shape}")
