"""Geometry-only arrival priors on the CTA arterial domain (the three baselines of the paper). None of them reads a DSA image.

Graph: domain voxels closer than EDGE_MM are linked, edge length = their distance. Seed = voxels within SEED_MM of the carotid root.
Radius per voxel = local radius of the arterial segmentation (classes 1-21 of the SemanticVessel labels); bridge cells take the median
radius of their 5 nearest non-bridge voxels. Arrival = time the contrast front reaches a voxel (no bolus spread); every global scale
(viscosity, inflow rate, pressure) cancels because arrivals are later mapped onto the DSA clock.
  floodfill   path length from the seed (uniform velocity), Dijkstra
  simplephys  "transit physics": sum of length / r along the fastest path (mean speed ~ r, from Poiseuille flow with Murray's law)
  poiseuille  "network physics": pressure solve on the voxel network. Edge conductance r_e^2 / L; pressure 1 at the seed; vessel ends
              (voxels farther from the seed than every neighbor within TIP_MM) drain to 0 through Murray outlets c * r_tip^3, c set by
              bisection so the mean tip pressure is 1 - NET_SHARE. Edge speed = r^2 |dP| / L, travel time = L / speed along the flow;
              arrival = fastest downstream path from the seed (NaN where no downstream path exists).
"""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

EDGE_MM, TIP_MM, SEED_MM, NET_SHARE = 0.9, 2.0, 3.0, 0.10


def solve_pressure(n, pairs, g, seed, tips, gout):
    """Node pressures: p = 1 on seed nodes, outlets to 0 with conductance gout at the tips, Laplacian solve on the other nodes."""
    i, j = pairs[:, 0], pairs[:, 1]
    A = coo_matrix((np.r_[g, g], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    out = np.zeros(n)
    out[tips] = gout
    L = (diags(deg + out) - A).tocsr()
    free = np.flatnonzero(~seed)
    rhs = -(L[free][:, np.flatnonzero(seed)] @ np.ones(int(seed.sum())))
    p = np.ones(n)
    p[free] = spsolve(L[free][:, free].tocsc(), rhs)
    return p


def voxel_radius(radius_at_pts, pts, is_bridge):
    """radius_at_pts: local radius looked up at each voxel (mm). Clipped at 0.5 mm; bridge cells -> median of 5 nearest non-bridge."""
    rad = np.asarray(radius_at_pts, np.float64).clip(0.5)
    nb = np.flatnonzero(~is_bridge)
    if is_bridge.any():
        rad[is_bridge] = np.median(rad[nb][cKDTree(pts[nb]).query(pts[is_bridge], k=5)[1]], axis=1)
    return rad


def arrivals(pts, seed, rad):
    """-> dict(floodfill, simplephys, poiseuille) arrival per voxel (NaN = unreached), info dict."""
    n = len(pts)
    pairs = cKDTree(pts).query_pairs(EDGE_MM, output_type="ndarray")
    elen = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    r_e = 0.5 * (rad[pairs[:, 0]] + rad[pairs[:, 1]])
    seeds = np.flatnonzero(seed)
    assert len(seeds), f"no domain voxel within {SEED_MM} mm of the carotid root"

    def undirected(w):
        return coo_matrix((np.r_[w, w], (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(n, n)).tocsr()

    flood = dijkstra(undirected(elen), indices=seeds, directed=False, min_only=True)
    simple = dijkstra(undirected(elen / r_e), indices=seeds, directed=False, min_only=True)
    fed = np.isfinite(flood)
    info = dict(n_voxels=n, n_seed=int(seed.sum()), n_connected=int(fed.sum()), radius_mm_p10_50_90=np.percentile(rad, [10, 50, 90]).round(2).tolist())

    # network physics on the seed-connected component
    idx = np.flatnonzero(fed)
    remap = -np.ones(n, int)
    remap[idx] = np.arange(len(idx))
    pk = pairs[fed[pairs[:, 0]] & fed[pairs[:, 1]]]
    ek = np.linalg.norm(pts[pk[:, 0]] - pts[pk[:, 1]], axis=1)
    rk = 0.5 * (rad[pk[:, 0]] + rad[pk[:, 1]])
    pk = remap[pk]
    m = len(idx)
    fl = flood[idx]
    nbrs = cKDTree(pts[idx]).query_ball_point(pts[idx], TIP_MM)
    tips = np.array([k for k in range(m) if fl[k] >= max(fl[j] for j in nbrs[k]) and not seed[idx[k]]], int)
    g = rk ** 2 / ek
    sk = seed[idx]
    rt3 = rad[idx][tips] ** 3
    target = 1 - NET_SHARE
    mtip = lambda c_: float(solve_pressure(m, pk, g, sk, tips, c_ * rt3)[tips].mean())    # noqa: E731
    lo, hi = -6.0, 6.0                                          # log10 c: bracket, then bisect
    while mtip(10 ** lo) < target:
        lo -= 3
    while mtip(10 ** hi) > target:
        hi += 3
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if mtip(10 ** mid) > target:
            lo = mid
        else:
            hi = mid
    c = 10 ** (0.5 * (lo + hi))
    p = solve_pressure(m, pk, g, sk, tips, c * rt3)
    dp = p[pk[:, 0]] - p[pk[:, 1]]
    speed = g * np.abs(dp)
    tt = ek / np.maximum(speed, 1e-15)
    down = np.where(dp >= 0, 0, 1)                              # flow runs from the higher-pressure end
    src = np.where(down == 0, pk[:, 0], pk[:, 1])
    dst = np.where(down == 0, pk[:, 1], pk[:, 0])
    ok = speed > 1e-12
    Gd = csr_matrix((tt[ok], (src[ok], dst[ok])), shape=(m, m))
    pois_k = dijkstra(Gd, indices=np.flatnonzero(sk), directed=True, min_only=True)
    pois = np.full(n, np.nan)
    pois[idx] = np.where(np.isfinite(pois_k), pois_k, np.nan)
    info.update(n_tips=int(len(tips)), murray_c=c, mean_tip_pressure=float(p[tips].mean()), poiseuille_reached=int(np.isfinite(pois).sum()))
    return dict(floodfill=np.where(fed, flood, np.nan), simplephys=np.where(fed, simple, np.nan), poiseuille=pois), info
