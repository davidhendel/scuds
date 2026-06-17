"""Seed-point strategies for SCMS (design hook 2.2, PLAN.md).

v1 ships ``"data"`` (seed on the data points themselves, optional subsample).
Phase-2 strategies (``uniform_grid``, ``density_weighted_grid``, ``density_cut``)
slot in here without touching the SCMS core.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def make_seeds(data, strategy="data", n_seeds=None, key=0):
    """Return an ``(M, D)`` array of seed coordinates.

    data: (N, D) sample positions.
    strategy: currently only ``"data"``.
    n_seeds: if given and < N, take a random subsample of the data as seeds.
    key: int or jax PRNGKey for the subsample draw.
    """
    if strategy != "data":
        raise NotImplementedError(
            f"seed strategy {strategy!r} is Phase 2; v1 supports only 'data'"
        )
    data = jnp.asarray(data)
    n = data.shape[0]
    if n_seeds is None or n_seeds >= n:
        return data
    if isinstance(key, int):
        key = jax.random.PRNGKey(key)
    idx = jax.random.choice(key, n, shape=(n_seeds,), replace=False)
    return data[idx]
