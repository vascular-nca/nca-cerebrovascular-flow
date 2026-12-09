"""World grid, cone-beam cameras and point projection.

World frame: millimeters, centered on the CTA/MRA volume center, world = A[:3, :3] @ (ijk - (shape - 1) / 2) for a NIfTI with affine A.
A camera is a tuple (source, t00, du, dv) of float64 3-vectors: detector pixel (row, col) sits at t00 + col * du + row * dv.
Cameras are stored per view in each domain file (key "cams"), so training never needs the registration code.
"""
import numpy as np

DETECTOR_PX = 512          # detector grid used throughout (0.6 mm pixels)


class Grid:
    """Regular world grid from lo to hi (inclusive) with spacing `step` mm. Flat index = C-order ravel of (i, j, k)."""

    def __init__(self, lo=(-100, -95, -40), hi=(100, 75, 90), step=1.0):
        self.lo, self.hi, self.step = np.array(lo, float), np.array(hi, float), float(step)
        self.axes = [np.arange(l, h + self.step / 2, self.step) for l, h in zip(self.lo, self.hi)]
        self.shape = tuple(len(a) for a in self.axes)
        self.n = int(np.prod(self.shape))

    @classmethod
    def from_npz(cls, z):
        return cls(lo=tuple(z["grid_lo"]), hi=tuple(z["grid_hi"]), step=float(z["grid_step"]))

    def points_of(self, flat_idx):
        """World coordinates (N, 3) of the given flat indices (same values as a full meshgrid of the axes)."""
        i, j, k = np.unravel_index(np.asarray(flat_idx, np.int64), self.shape)
        return np.stack([self.axes[0][i], self.axes[1][j], self.axes[2][k]], 1)

    def all_points(self):
        X, Y, Z = np.meshgrid(*self.axes, indexing="ij")
        return np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    def flat_of_world(self, world):
        """Nearest grid cell of world points -> (flat index, inside-grid flag)."""
        ijk = np.round((np.asarray(world, float) - self.lo) / self.step).astype(int)
        ok = ((ijk >= 0) & (ijk < np.array(self.shape))).all(axis=1)
        flat = np.ravel_multi_index(tuple(np.clip(ijk, 0, np.array(self.shape) - 1).T), self.shape)
        return flat, ok


def project(points, cam):
    """World points (N, 3) -> (row, col, depth_mm) on the camera's detector grid (continuous)."""
    s, t00, du, dv = cam
    n = np.cross(du, dv)
    rel = np.asarray(points, float) - s
    lam = ((t00 - s) @ n) / (rel @ n)
    q = s + lam[:, None] * rel
    return ((q - t00) @ dv) / (dv @ dv), ((q - t00) @ du) / (du @ du), np.linalg.norm(rel, axis=1)


def project_points(points, cam, grid_px=DETECTOR_PX, chunk=1_000_000):
    """-> (flat pixel index int32, -1 if outside the detector; depth mm float32). Nearest pixel."""
    pix = np.empty(len(points), np.int32)
    dep = np.empty(len(points), np.float32)
    for a in range(0, len(points), chunk):
        r, c, d = project(points[a:a + chunk], cam)
        ri, ci = np.round(r).astype(np.int64), np.round(c).astype(np.int64)
        ok = (ri >= 0) & (ri < grid_px) & (ci >= 0) & (ci < grid_px)
        pix[a:a + chunk] = np.where(ok, ri * grid_px + ci, -1)
        dep[a:a + chunk] = d
    return pix, dep


def sub_offsets(step):
    """The 8 sub-points (+-step/4 per axis) each voxel is splatted with."""
    q = step / 4
    return np.array([(a, b, c) for a in (-q, q) for b in (-q, q) for c in (-q, q)])


def camera_from_pose(rotation=None, translation=None, matrix=None, sdd=1020.0, grid_px=DETECTOR_PX, pixel_mm=0.6):
    """Registration pose -> camera tuple, with DiffDRR's detector convention (orientation "AP", reversed x axis).

    Give either (rotation [rad, Euler ZYX], translation [mm]) as produced by GeoPose, or a 4x4 DiffDRR pose `matrix`.
    Requires torch and diffdrr (only needed when building domains, not for training).
    """
    import torch
    from diffdrr.detector import Detector
    from diffdrr.pose import RigidTransform, convert

    reorient = torch.tensor([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=torch.float32)
    det = Detector(float(sdd), grid_px, grid_px, pixel_mm, pixel_mm, 0.0, 0.0, reorient, n_subsample=None, reverse_x_axis=True)
    if matrix is not None:
        pose = RigidTransform(torch.as_tensor(np.asarray(matrix, np.float32)[None]))
    else:
        pose = convert(torch.as_tensor(np.reshape(rotation, (1, 3)), dtype=torch.float32),
                       torch.as_tensor(np.reshape(translation, (1, 3)), dtype=torch.float32),
                       parameterization="euler_angles", convention="ZYX")
    with torch.no_grad():
        source, target = det(pose, None)
    s = source[0, 0].numpy().astype(np.float64)
    T = target[0].numpy().astype(np.float64).reshape(grid_px, grid_px, 3)
    return s, T[0, 0], T[0, 1] - T[0, 0], T[1, 0] - T[0, 0]
