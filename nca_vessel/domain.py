"""Building the NCA vessel domain of one patient on a 0.5 mm world grid.

  1. vessel cells       cells covered by the segmentation (sampling.cell_mask)
  2. injected side      keep the vessels one carotid injection can fill: each segmentation class is "keep", "cond" (kept only if
                        26-connected to the seed, e.g. a fetal-type PCA) or "drop" (contralateral / posterior circulation)
  3. seed               the carotid root; the arterial NCA pins every domain cell within 3 mm of it
  4. tube bridges       broken-off artery pieces are reconnected (bridges.py)
Domain file (npz): domain_idx (flat grid indices, sorted), sdist (signed distance to the brain surface, mm, float16), cams (4, 4, 3)
camera tuples for views lateral / PA (+ two unused slots), runs (DSA run file per view), carotid_root (3,), carotid_side, reg_loss,
grid_lo, grid_hi, grid_step.
"""
import numpy as np
from scipy import ndimage

SEED_MM = 3.0


def connected_to_seed(grid, idx, cand, pts, root, seed_mm=SEED_MM, seed_ok=None):
    """bool over idx: candidate cells in a 26-connected component (of the candidate cells) that holds a seed cell."""
    vol = np.zeros(grid.n, bool); vol[idx[cand]] = True
    comp, _ = ndimage.label(vol.reshape(grid.shape), np.ones((3, 3, 3), int))
    cid = comp.ravel()[idx]
    seed = (cand if seed_ok is None else seed_ok) & (np.linalg.norm(pts - root, axis=1) <= seed_mm)
    assert seed.any(), "no seed cells in the kept domain"
    return np.isin(cid, list(set(cid[seed].tolist()) - {0}))


def select(grid, idx, labels, keep, cond, root, artery_classes=None):
    """Keep mask over idx for classes `keep`, plus `cond` classes connected to the seed through kept arteries.
    artery_classes: classes counted for connectivity and seeding (default: keep + cond)."""
    pts = grid.points_of(idx)
    base = np.isin(labels, keep)
    cand = base | np.isin(labels, cond)
    art = cand if artery_classes is None else cand & np.isin(labels, artery_classes)
    conn = connected_to_seed(grid, idx, art, pts, root, seed_ok=art)
    return base | (np.isin(labels, cond) & conn)


def subset(z, km):
    """Per-cell arrays of a domain dict restricted to km (cams and scalars unchanged)."""
    n = len(z["domain_idx"])
    return {k: (z[k][km] if (np.ndim(z[k]) >= 1 and len(z[k]) == n and k != "cams") else z[k]) for k in z}


def save(path, idx, sdist, cams, runs, root, side, reg_loss, grid):
    np.savez_compressed(path, domain_idx=np.asarray(idx).astype(np.int32), sdist=np.asarray(sdist).astype(np.float16), cams=np.asarray(cams),
                        runs=np.asarray(runs), carotid_root=np.asarray(root), carotid_side=side, reg_loss=np.asarray(reg_loss),
                        grid_lo=grid.lo, grid_hi=grid.hi, grid_step=grid.step)
