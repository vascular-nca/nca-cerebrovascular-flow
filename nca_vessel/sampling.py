"""Sampling a native-resolution segmentation (CTA or MRA voxel grid) onto the 0.5 mm world grid.

A grid cell is vessel if a native vessel voxel center falls inside it OR the native voxel containing the cell center is vessel
(the second rule keeps thin vessels connected when the scan is coarser than the cell). A cell's label is the most common non-zero
label among the native voxels inside it, falling back to the native voxel at the cell center.
World convention: world = A[:3, :3] @ (ijk - (shape - 1) / 2).
"""
import numpy as np
from scipy import ndimage

CELL_MM = 0.5


def native_coords(img, pts):
    A = img.affine[:3, :3]
    center = (np.array(img.shape[:3]) - 1) / 2.0
    return (np.linalg.inv(A) @ np.asarray(pts, float).T).T + center, A


def nearest_lookup(img, arr, pts):
    """Value of the native voxel containing each world point (0 outside the volume)."""
    ijk, _ = native_coords(img, pts)
    q = np.round(ijk).astype(int)
    shape = np.array(arr.shape)
    ok = ((q >= 0) & (q < shape)).all(1)
    s = np.clip(q, 0, shape - 1)
    return np.where(ok, np.asarray(arr)[s[:, 0], s[:, 1], s[:, 2]], 0)


def _cell_values(img, arr, pts, cell_mm):
    arr = np.asarray(arr)
    pts = np.atleast_2d(np.asarray(pts, float))
    ijk, A = native_coords(img, pts)
    shape = np.array(arr.shape)
    zooms = np.array(img.header.get_zooms()[:3], float)
    reach = np.ceil(cell_mm / 2 / zooms - 1e-6).astype(int)
    base = np.round(ijk).astype(int)
    offs = np.array([(i, j, k) for i in range(-reach[0], reach[0] + 1) for j in range(-reach[1], reach[1] + 1)
                     for k in range(-reach[2], reach[2] + 1)])
    vals = []
    for o in offs:
        q = base + o
        world_off = (A @ (q - ijk).T).T
        inside = (np.abs(world_off) <= cell_mm / 2 + 1e-6).all(1) & ((q >= 0) & (q < shape)).all(1)
        s = np.clip(q, 0, shape - 1)
        vals.append(np.where(inside, arr[s[:, 0], s[:, 1], s[:, 2]], 0))
    V = np.stack(vals, 1)
    if np.issubdtype(arr.dtype, np.floating):
        return V.max(1)
    V = V.astype(np.int64)
    out = np.zeros(len(pts), np.int64)
    best = np.zeros(len(pts), np.int64)
    for value in np.unique(V[V > 0]):
        c = (V == value).sum(1)
        better = c > best
        out[better], best[better] = value, c[better]
    return out


def cell_lookup(img, arr, pts, cell_mm=CELL_MM):
    """Per world point: integer arrays -> most common non-zero native value inside the cell; float arrays -> the maximum.
    Where that is 0, the native voxel at the cell center is used instead."""
    v = _cell_values(img, arr, pts, cell_mm)
    miss = v == 0
    if miss.any():
        v = v.copy()
        v[miss] = nearest_lookup(img, arr, np.atleast_2d(np.asarray(pts, float))[miss])
    return v


def cell_mask(img, lab, grid):
    """bool over the grid: cells holding a native vessel voxel center, plus cells whose center lies in a vessel voxel."""
    nz = np.argwhere(np.asarray(lab) > 0)
    center = (np.array(img.shape[:3]) - 1) / 2.0
    w = (img.affine[:3, :3] @ (nz - center).T).T
    cell = np.round((w - grid.lo) / grid.step).astype(int)
    shape = np.array(grid.shape)
    inb = ((cell >= 0) & (cell < shape)).all(1)
    m = np.zeros(grid.n, bool)
    m[np.ravel_multi_index(tuple(cell[inb].T), grid.shape)] = True
    zooms = np.abs(np.array(img.header.get_zooms()[:3], float))
    it = int(np.ceil(zooms.max() / grid.step)) + 1
    cand = ndimage.binary_dilation(m.reshape(grid.shape), np.ones((3, 3, 3), bool), iterations=it).ravel() & ~m
    ci = np.flatnonzero(cand)
    lab = np.asarray(lab)
    for s in range(0, len(ci), 2_000_000):
        c = ci[s:s + 2_000_000]
        m[c[nearest_lookup(img, lab, grid.points_of(c)) > 0]] = True
    return m


def local_radius(mask, zooms, window_mm=3.0):
    """Distance to the mask boundary (mm), maximized over a window: roughly the radius at the nearest centerline."""
    edt = ndimage.distance_transform_edt(mask, sampling=zooms).astype(np.float32)
    return ndimage.maximum_filter(edt, size=tuple(np.maximum(1, np.round(2 * window_mm / zooms).astype(int) | 1)))
