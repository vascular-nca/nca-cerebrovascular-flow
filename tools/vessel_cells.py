"""Rasterize a whole vessel segmentation (every label > 0, both hemispheres) onto a rollout's 0.5 mm grid. The project page shows
these cells as "unfilled vessels, whole brain"; export_web.py --context keeps the ones outside the NCA domain.

The grid has the origin and step of --like and is extended to cover the whole segmentation, so indices can be negative.
--flip_y: TAIR segmentations, whose arrays are flipped along axis 1 before use (as in experiments/tair/prep/common.py).
Writes <out>: ijk (int32, cell indices relative to the --like grid origin), grid_lo, grid_step.
Usage: vessel_cells.py <seg.nii.gz> --like <smooth_pred.npz or domain npz> --out cells.npz [--flip_y]
"""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nca_vessel.geometry import Grid             # noqa: E402
from nca_vessel.sampling import cell_mask        # noqa: E402

PAD = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seg")
    ap.add_argument("--like", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip_y", action="store_true")
    a = ap.parse_args()
    img = nib.load(a.seg)
    arr = np.rint(np.asanyarray(img.dataobj)).astype(np.int16)
    if a.flip_y:
        arr = np.ascontiguousarray(arr[:, ::-1, :])
        hdr_zooms = img.header.get_zooms()[:3]
        img = nib.Nifti1Image(arr, img.affine)
        img.header.set_zooms(hdr_zooms)
    lab = (arr > 0).astype(np.uint8)
    z = np.load(a.like)
    lo, step = np.asarray(z["grid_lo"], float), float(z["grid_step"])
    center = (np.array(img.shape[:3]) - 1) / 2.0
    w = (img.affine[:3, :3] @ (np.argwhere(lab > 0) - center).T).T
    g = Grid(lo=tuple(lo + (np.floor((w.min(0) - lo) / step) - PAD) * step), hi=tuple(lo + (np.ceil((w.max(0) - lo) / step) + PAD) * step),
             step=step)
    idx = np.flatnonzero(cell_mask(img, lab, g))
    ijk = np.round((g.points_of(idx) - lo) / step).astype(np.int32)
    np.savez_compressed(a.out, ijk=ijk, grid_lo=lo, grid_step=step)
    print(f"{Path(a.seg).name}: {len(ijk)} vessel cells", flush=True)


if __name__ == "__main__":
    main()
