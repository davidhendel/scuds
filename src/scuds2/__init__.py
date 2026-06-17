"""scuds2 — standalone JAX SCMS (subspace-constrained mean shift) ridge finder.

Phase-1 public surface. See PLAN.md for the build plan and COMPARISON.md for the
static analysis of the reference implementations this was ported from.
"""

from .bandwidth import resolve_bandwidth, silverman
from .compat import LegacyRidge, do_meanshift
from .io import from_scfgpu_snap
from .kde import PointKDE, kde_terms
from .morphology import gen_test_set, get_stats_orth
from .scms import (
    RidgeResult,
    StreamRidge,
    filter_ridge,
    ridge_quality,
    unique_modes,
)
from .seeding import make_seeds

__all__ = [
    "StreamRidge",
    "RidgeResult",
    "PointKDE",
    "kde_terms",
    "make_seeds",
    "unique_modes",
    "ridge_quality",
    "filter_ridge",
    "gen_test_set",
    "get_stats_orth",
    "silverman",
    "resolve_bandwidth",
    "from_scfgpu_snap",
    "do_meanshift",
    "LegacyRidge",
]
