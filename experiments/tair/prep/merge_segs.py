"""Merge the COSTA and TopBrain MRA segmentations of one patient (native MRA grid, not flipped).

  vessel  = COSTA | TopBrain
  labels  = TopBrain's artery labels (1-42) spread over the merged vessel by a 26-connected multi-source breadth-first search inside the
            vessel mask: each COSTA-only voxel takes the label of the TopBrain voxel it is first reached from. Pieces without any TopBrain
            voxel = 99.
Writes <out>/<pid>_merged_labels.nii.gz (int16).
Usage: merge_segs.py <pid> --tair d --segs d --out d
"""
import argparse
from collections import deque
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from common import UNLABELED, mra_path


def geodesic_labels(U, markers):
    sl = ndimage.find_objects(U.astype(np.uint8))[0]
    u = np.pad(U[sl], 1)
    lab = np.pad(np.where(U, markers, 0)[sl], 1).astype(np.int16).ravel()
    uf = u.ravel()
    st = np.array(u.shape)
    strides = (st[1] * st[2], st[2], 1)
    offs = [a * strides[0] + b * strides[1] + c for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    q = deque(np.flatnonzero(lab > 0).tolist())
    while q:
        i = q.popleft()
        l = lab[i]
        for o in offs:
            j = i + o
            if uf[j] and lab[j] == 0:
                lab[j] = l
                q.append(j)
    out = np.zeros(U.shape, np.int16)
    out[sl] = lab.reshape(u.shape)[1:-1, 1:-1, 1:-1]
    return out


def merge(pid, tair, segs, out):
    mra = nib.load(mra_path(tair, pid))
    c_img = nib.load(Path(segs) / "costa" / f"{pid}.nii.gz")
    t_img = nib.load(Path(segs) / "topbrain" / f"{pid}.nii.gz")
    for im in (c_img, t_img):
        assert im.shape[:3] == mra.shape[:3] and np.allclose(im.affine, mra.affine, atol=1e-3), "segmentation grid differs from the MRA"
    C = np.asanyarray(c_img.dataobj) > 0
    tb = np.rint(np.asanyarray(t_img.dataobj)).astype(np.int16)
    T = tb > 0
    U = C | T
    lab = geodesic_labels(U, np.where(T, tb, 0))
    assert (lab[T] == tb[T]).all()
    lab[U & (lab == 0)] = UNLABELED
    Path(out).mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(lab, mra.affine, mra.header), Path(out) / f"{pid}_merged_labels.nii.gz")
    return int(U.sum()), int((lab == UNLABELED).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    ap.add_argument("--tair", required=True)
    ap.add_argument("--segs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n, n99 = merge(a.pid, a.tair, a.segs, a.out)
    print(f"{a.pid}: {n} vessel voxels, {n99} without a TopBrain label", flush=True)
