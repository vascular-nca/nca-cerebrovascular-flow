"""Signed distance to the brain surface (mm; positive inside, negative outside, -99 outside the scan), used as a static NCA input and
to define the tissue parcels of the venous stage.

  from_mask        from a binary brain mask on the native scan grid (e.g. HD-BET on MRA)
  from_cta         from the CTA intensities alone, no segmentation: soft tissue (-10..90 HU), the component around a point inside the
                   brain, closed by 4 mm (so vessels next to bone are included), computed on a 2x downsampled grid
"""
import numpy as np
from scipy import ndimage as ndi

CTA_WORLD_CROP = dict(x=(-100.0, 100.0), y=(-95.0, 75.0), z=(-40.0, 90.0))
BRAIN_SEED_WORLD = np.array([0.0, -20.0, 25.0])      # near the head midline, inside the brain (world frame centered on the scan)


def from_mask(img, mask, pts):
    """img: NIfTI giving the grid and affine; mask: bool array on that grid; pts (N, 3) world mm."""
    z = np.abs(np.array(img.header.get_zooms()[:3], float))
    d = ndi.distance_transform_edt(mask, sampling=z) - ndi.distance_transform_edt(~mask, sampling=z)
    A = img.affine[:3, :3]
    c = (np.array(img.shape[:3]) - 1) / 2.0
    q = np.round((np.linalg.inv(A) @ np.asarray(pts, float).T).T + c).astype(int)
    ok = ((q >= 0) & (q < np.array(mask.shape))).all(1)
    out = np.full(len(pts), -99.0, np.float32)
    out[ok] = d[q[ok, 0], q[ok, 1], q[ok, 2]]
    return out


class CtaCrop:
    """CTA cropped to the intracranial world box, with crop index <-> world mm mapping (axis-aligned affine assumed)."""

    def __init__(self, img, world_crop=CTA_WORLD_CROP):
        vol = np.asarray(img.dataobj, dtype=np.float32)
        self.D = np.diag(img.affine)[:3].astype(np.float64)
        self.center = (np.array(vol.shape) - 1) / 2.0
        lo, hi = [], []
        for ax, key in enumerate("xyz"):
            a, b = sorted(self.center[ax] + np.array(world_crop[key]) / self.D[ax])
            lo.append(int(round(a))); hi.append(int(round(b)))
        self.idx0 = np.array(lo)
        self.hu = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        self.shape = self.hu.shape

    def crop_idx_of(self, world):
        return np.asarray(world, dtype=np.float64) / self.D + self.center - self.idx0


def from_cta(img, world_points, factor=2):
    crop = CtaCrop(img)
    f = factor
    n = (np.array(crop.shape) // f) * f
    h = crop.hu[:n[0], :n[1], :n[2]].reshape(n[0] // f, f, n[1] // f, f, n[2] // f, f).mean(axis=(1, 3, 5))
    vox = np.abs(crop.D) * f
    soft = (h > -10) & (h < 90)
    core = ndi.distance_transform_edt(soft, sampling=vox) > 2.5
    lab, _ = ndi.label(core)
    seed = np.clip(np.round(crop.crop_idx_of(BRAIN_SEED_WORLD[None])[0] / f).astype(int), 0, np.array(lab.shape) - 1)
    lid = lab[tuple(seed)]
    if lid == 0:
        _, (ii, jj, kk) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        lid = lab[ii[tuple(seed)], jj[tuple(seed)], kk[tuple(seed)]]
    comp = lab == lid
    brain = soft & (ndi.distance_transform_edt(~comp, sampling=vox) <= 2.5)
    dil = ndi.distance_transform_edt(~brain, sampling=vox) <= 4.0
    closed = ndi.distance_transform_edt(dil, sampling=vox) > 4.0
    closed = ndi.binary_fill_holes(closed | brain)
    dist = ndi.distance_transform_edt(closed, sampling=vox).astype(np.float32)
    dist = dist - ndi.distance_transform_edt(~closed, sampling=vox).astype(np.float32)
    out = np.full(len(world_points), -99.0, np.float32)
    for a in range(0, len(world_points), 5_000_000):
        idx = np.round(crop.crop_idx_of(world_points[a:a + 5_000_000]) / f).astype(int)
        ok = ((idx >= 0) & (idx < np.array(dist.shape))).all(axis=1)
        o = out[a:a + 5_000_000]
        o[ok] = dist[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    return out


def from_cta_on_grid(img, grid):
    """Signed distance for every cell of a grid (float16, the vein stage's brain_sdist file)."""
    return from_cta(img, grid.all_points()).astype(np.float16)
