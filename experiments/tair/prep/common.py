"""Shared conventions of the TAIR (TOF-MRA + biplane DSA) preparation scripts.

Inputs (see experiments/tair/README.md for where to get them):
  <tair>/<pid>/SCANS/MRA-H_defaced.nii.gz          native TOF-MRA
  <tair>/<pid>/FLUORO/...                          DSA screen recordings (paths given in poses.json)
  <segs>/{costa,topbrain}/<pid>.nii.gz             MRA vessel segmentations (native MRA grid)
  <reg>/transforms/poses.json                      biplane pair per patient: injected side, per view M_tto_native (4x4 pose), DSA crop,
                                                   video frame range, frontal mirror flag
  <reg>/pairs.csv                                  per pair: registration error (mean projected centerline distance, mm)
  <reg>/dsa/segmentation_runs.csv                  per DSA run: crop, video frame count, de-duplicated frame indices, arterial phase
  <reg>/dsa/segmentation/<tag>_art.png, _frame.nii.gz   DSA vessel labels (1 artery, 2 ICA trunk) on the arterial MIP / per frame
  <reg>/dsa/skull/<tag>_SKULL_mask.png             valid (non-text) DSA pixels
  <reg>/mra/hdbet_brain_masks/<pid>_bet.nii.gz     brain mask of the MRA

Conventions:
  * MRA voxel arrays (and every mask on that grid) are flipped along voxel axis 1 before use, affine unchanged (flipped_image).
  * world (mm) = A[:3, :3] @ (ijk - (shape - 1) / 2), as in nca_vessel.sampling.
  * cameras: DiffDRR detector, SDD 1020 mm, 512 px / 0.6 mm (same detector as the registration's 256 px / 1.2 mm).
  * view 0 = lateral (run "a"), view 1 = frontal (run "b").
"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np

SDD = 1020.0
GRID, H_REG = 512, 256
VIEWS = ("lateral", "frontal")
RUN_OF_VIEW = {"lateral": "a", "frontal": "b"}
UNLABELED = 99
ICA = {"R": 4, "L": 6}


def pair(reg, pid):
    """(pair key, pair dict) of the registered biplane pair of this patient."""
    poses = json.loads((Path(reg) / "transforms" / "poses.json").read_text())
    keys = [k for k in poses if k.split()[0] == pid]
    assert len(keys) == 1, (pid, keys)
    return keys[0], poses[keys[0]]


def flipped_image(path):
    img = nib.load(path)
    arr = np.ascontiguousarray(np.asanyarray(img.dataobj)[:, ::-1, :])
    out = nib.Nifti1Image(arr, img.affine)
    out.header.set_zooms(img.header.get_zooms()[:3])
    return out


def mra_path(tair, pid):
    return Path(tair) / pid / "SCANS" / "MRA-H_defaced.nii.gz"


def world_of_ijk(img, ijk):
    A = img.affine[:3, :3]
    c = (np.array(img.shape[:3]) - 1) / 2.0
    return (A @ (np.asarray(ijk, float) - c).T).T


def detector_to_crop(rc, crop):
    """(N, 2) [row, col] on the 512 detector -> continuous [row, col] in the DSA crop (pixel centers at integers), including the
    letterbox to a square and the left-right mirror of the registration."""
    rc = np.asarray(rc, float)
    u = (rc[:, 1] + 0.5) * H_REG / GRID
    v = (rc[:, 0] + 0.5) * H_REG / GRID
    h, w = crop["r1"] - crop["r0"], crop["c1"] - crop["c0"]
    s = max(h, w)
    x = u * s / H_REG - (s - w) // 2
    y = v * s / H_REG - (s - h) // 2
    if crop["mirror"]:
        x = w - x
    return np.stack([y - 0.5, x - 0.5], 1)


def crop_to_detector(img2d, crop, order=1, cval=0.0):
    """Resample a crop-space 2D array onto the 512 x 512 detector (order 1 bilinear, 0 nearest); outside the crop -> cval."""
    from scipy.ndimage import map_coordinates
    rr, cc = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing="ij")
    q = detector_to_crop(np.stack([rr.ravel(), cc.ravel()], 1), crop)
    out = map_coordinates(np.asarray(img2d, np.float32), q.T, order=order, mode="constant", cval=np.nan)
    h, w = np.asarray(img2d).shape
    inside = (q[:, 0] >= -0.5) & (q[:, 0] <= h - 0.5) & (q[:, 1] >= -0.5) & (q[:, 1] <= w - 0.5)
    return np.where(inside & np.isfinite(out), out, cval).reshape(GRID, GRID)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
