"""Differentiable cone-beam projection of a voxel field onto a DSA view.

Each 0.5 mm voxel is splatted onto the detector pixels of 8 sub-points (+-step/4 per axis), each carrying 1/8 of its value, because a
0.5 mm voxel projects to ~0.75 mm, larger than a 0.6 mm detector pixel. The voxel -> pixel table is precomputed once per view.
  render(a, view, "sum")       per-pixel ray sum of a
  render(a, view, "noisy_or")  1 - exp(-ray sum), which saturates like DSA darkness
"""
import numpy as np
import torch

from .geometry import DETECTOR_PX, project_points, sub_offsets


class Projector:
    def __init__(self, points, step, cams, device="cpu", grid_px=DETECTOR_PX):
        """points: (n, 3) world coordinates of the voxels, in the order of the state vector. cams: one camera tuple per view."""
        self.G = grid_px
        self.n = len(points)
        self.pix, self.valid = [], []
        for cam in cams:
            P = np.empty((self.n, 8), np.int64)
            for k, o in enumerate(sub_offsets(step)):
                P[:, k], _ = project_points(points + o, cam, grid_px)
            self.valid.append(torch.as_tensor(P >= 0, device=device))
            self.pix.append(torch.as_tensor(np.where(P >= 0, P, 0), device=device))

    def render(self, a, view, mode="noisy_or"):
        """a: (n,) or (n, C) -> (G, G) or (C, G, G)."""
        squeeze = a.dim() == 1
        a = a[:, None] if squeeze else a
        w = self.valid[view].to(a.dtype) / 8.0
        contrib = (a[:, None, :] * w[:, :, None]).reshape(-1, a.shape[1])
        out = torch.zeros(self.G * self.G, a.shape[1], dtype=a.dtype, device=a.device)
        out.index_add_(0, self.pix[view].reshape(-1), contrib)
        if mode == "noisy_or":
            out = 1 - torch.exp(-out)
        out = out.T.reshape(a.shape[1], self.G, self.G)
        return out[0] if squeeze else out

    def footprint(self, view, device=None):
        """bool (G, G): pixels any voxel projects to."""
        ones = torch.ones(self.n, device=device or self.pix[view].device)
        return self.render(ones, view, "sum") > 0
