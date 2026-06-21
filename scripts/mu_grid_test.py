"""Quick test: is μ trustworthy on gridded super-particles, or do we need full data?

Find the ridge on the grid (fast), then at each ridge point compute μ three ways:
  full       — unweighted counts over ALL particles (the H19 metric; reference)
  grid_wt    — mass-weighted over super-particles (cell mass ∝ particle count)
  grid_naive — UNWEIGHTED over super-particles (what mu_sigma_box would give on the
               grid — each cell counts as 1, ignoring occupancy)

Expectation: grid_naive is badly wrong; grid_wt is closer but degraded by the coarse
box histogram (cells at h/3 across a 4h window) + centroid collapse. Confirms whether
μ should be measured on full data regardless of where the ridge was found.
"""
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import sim_sources as S
import asymmetry_uncertainty as AU
from scuds2 import StreamRidge
from scuds2.scms import ridge_quality


def mu_weighted(pts, w, c, normal, bp, bpa, m=5):
    """Mass-weighted orthogonal-series μ over a box (numpy; mirrors mu_sigma_box)."""
    theta = np.arctan2(normal[0], normal[1])
    cc, ss = np.cos(theta), np.sin(theta)
    rd = (pts - c) @ np.array([[cc, -ss], [ss, cc]]).T
    along, perp = rd[:, 0], rd[:, 1]
    inb = (np.abs(along) < bpa / 2) & (np.abs(perp) < bp / 2)
    if inb.sum() <= m:
        return np.nan
    rebase = perp[inb] * (2 * np.pi / bp)
    ww = w[inb]
    j = np.arange(1, m + 1)[:, None]
    a = (np.cos(j * rebase[None, :]) * ww[None, :]).sum(1)
    b = (np.sin(j * rebase[None, :]) * ww[None, :]).sum(1)
    Sa, Sb = np.abs(a).sum(), np.abs(b).sum()
    return Sb / (Sa + Sb)


def main():
    h = 11.0; bp, bpa, m = 4 * h, 2 * h, 5
    pos, mass, fname = S.load_debris(AU.SNAP121)        # planar shell snapshot
    P = np.ascontiguousarray(pos[:, :2])
    rng = np.random.default_rng(0)
    sr = StreamRidge(pos=P, mass=mass, h=h, d=1, grid_cell=h / 3)
    sd = rng.choice(sr.pos.shape[0], 3000, replace=False)
    res = sr.fit(seeds=np.asarray(sr.pos)[sd], tol=1e-4, max_iter=400)
    coords = np.asarray(res.coords); q = ridge_quality(res)
    conv = np.asarray(res.converged); normals = np.asarray(res.eigvecs)[:, :, 0]
    Rc = np.hypot(coords[:, 0], coords[:, 1])
    good = np.where(conv & (q > 0.5) & (Rc > 50))[0]
    good = rng.choice(good, min(400, good.size), replace=False)

    treeP = cKDTree(P)
    gP = np.asarray(sr.pos); gW = np.asarray(sr.mass); treeG = cKDTree(gP)
    rad = np.hypot(bpa / 2, bp / 2) + 1.0
    mF, mGw, mGn = [], [], []
    for k in good:
        n = normals[k]
        iF = treeP.query_ball_point(coords[k], rad)
        mF.append(mu_weighted(P[iF], np.ones(len(iF)), coords[k], n, bp, bpa, m))
        iG = treeG.query_ball_point(coords[k], rad)
        mGw.append(mu_weighted(gP[iG], gW[iG], coords[k], n, bp, bpa, m))
        mGn.append(mu_weighted(gP[iG], np.ones(len(iG)), coords[k], n, bp, bpa, m))
    mF, mGw, mGn = map(np.array, (mF, mGw, mGn))
    ok = np.isfinite(mF) & np.isfinite(mGw) & np.isfinite(mGn)
    print(f"RESULT snap={fname}  n_ridge_tested={ok.sum()}")
    print(f"RESULT median mu  full={np.median(mF[ok]):.3f}  grid_wt={np.median(mGw[ok]):.3f}  "
          f"grid_naive={np.median(mGn[ok]):.3f}")
    print(f"RESULT median|Δ|  grid_wt-full={np.median(np.abs(mGw[ok]-mF[ok])):.3f}  "
          f"grid_naive-full={np.median(np.abs(mGn[ok]-mF[ok])):.3f}")
    print(f"RESULT corr       grid_wt-full={np.corrcoef(mGw[ok],mF[ok])[0,1]:.3f}  "
          f"grid_naive-full={np.corrcoef(mGn[ok],mF[ok])[0,1]:.3f}")


if __name__ == "__main__":
    main()
