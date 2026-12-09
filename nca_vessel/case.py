"""One patient ("case"): the vessel domains, labels and registered biplane DSA, described by a small JSON file.

case.json keys (paths relative to the JSON file or absolute):
  pid                  patient id (used in output names)
  artery_domain        domain npz of the injected-side vessel tree (see docs/DATA_FORMAT.md): domain_idx, sdist, cams, runs,
                       carotid_root, carotid_side, grid_lo, grid_hi, grid_step
  artery_bridges       optional npz with world_mm of bridge cells (labeled artery)
  labels               optional NIfTI on the native scan grid: 1 = artery, 2 = vein. Or set labels_from_semantic: true to derive it
                       from semantic_labels (vein = vein_label, artery = every other class).
                       Missing -> every domain cell is artery (TOF-MRA has no veins).
  vein_domain          optional domain npz holding the veins (vein stage only); its label-2 cells are the vein compartment
  semantic_labels      optional multi-class vessel segmentation (vein stage: distal-artery classes and vein radius)
  distal_labels        classes of semantic_labels that feed the tissue (default: the SemanticVessel M2+, A2+ and other-artery classes)
  vein_label           class of the veins in semantic_labels (default 22)
  brain_sdist          optional npy, signed distance (mm) to the brain surface on the vein domain's full grid (vein stage)
  dsa_dir              folder with one npz per DSA run, named <run>.npz (runs from the domain file, view 0 = lateral, 1 = PA)
  arterial_phase_only  if true, each view is cut after its "art_range_frames"[1] (arterial-only runs, e.g. TOF-MRA)
"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.spatial import cKDTree

from .geometry import Grid
from .model import build_operators, neighbor_tables, to_device
from .projector import Projector
from .sampling import cell_lookup

FRAME_S = 0.5                    # the time grid: K NCA steps per 0.5 s
VESSEL_W, BG_W = 50.0, 0.05      # loss weights: artery pixels, background pixels
SEED_MM = 3.0                    # arterial seed: domain voxels within this distance of the carotid root
OUTFLOW_BAND_MM = 3.0


class Case:
    def __init__(self, path):
        self.path = Path(path)
        self.cfg = json.loads(self.path.read_text())
        self.pid = self.cfg["pid"]

    def file(self, key):
        v = self.cfg.get(key)
        if v is None:
            return None
        p = Path(v)
        return p if p.is_absolute() else (self.path.parent / p)

    def labels(self, pts, bridge_world=None, grid_step=0.5):
        """Per world point: 1 artery / 2 vein (0 unlabeled). Bridge cells are artery."""
        if self.cfg.get("labels_from_semantic"):              # artery = any non-vein class, vein = vein_label
            img = nib.load(self.file("semantic_labels"))
            s = np.asarray(img.dataobj)
            vl = self.cfg.get("vein_label", 22)
            arr = np.where((s > 0) & (s != vl), 1, np.where(s == vl, 2, 0)).astype(s.dtype)
        elif self.file("labels") is not None:
            img = nib.load(self.file("labels"))
            arr = np.asarray(img.dataobj)
        else:
            return np.ones(len(pts), np.int64)
        lab = cell_lookup(img, arr, pts, grid_step)
        if bridge_world is not None and len(bridge_world):
            bridge = {tuple(q) for q in np.round(bridge_world / grid_step).astype(int)}
            lab[np.array([tuple(q) in bridge for q in np.round(np.asarray(pts) / grid_step).astype(int)])] = 1
        return lab


def load_compartment(case, which, label):
    """Voxels of one compartment (1 artery / 2 vein) of a domain file, in domain-file order."""
    z = np.load(case.file(which))
    grid = Grid.from_npz(z)
    full = z["domain_idx"].astype(np.int64)
    pts_full = grid.points_of(full)
    bf = case.file("artery_bridges")
    bridge = np.load(bf)["world_mm"] if bf is not None else None
    keep = case.labels(pts_full, bridge, grid.step) == label
    idx = full[keep]
    return dict(z=z, grid=grid, idx=idx, pts=pts_full[keep], sdist=z["sdist"][keep].astype(np.float32))


def load_views(case, z):
    """Both DSA views: darkness (T, 512, 512), artery mask, onset frame, frame times (s)."""
    views = []
    for iv in (0, 1):
        d = np.load(case.file("dsa_dir") / f"{z['runs'][iv]}.npz")
        dark = d["darkness"].astype(np.float32)
        T = int(d["n_frames"])
        times = np.asarray(d["times_s"], float) if "times_s" in d.files else np.arange(T) * FRAME_S
        on = int(d["onset_idx"])
        if case.cfg.get("arterial_phase_only") and "art_range_frames" in d.files:
            a1 = int(d["art_range_frames"][1])
            if a1 >= on:
                T = a1 + 1
                dark = dark[:T]
        views.append(dict(dark=dark, artery=d["artery"], arrival=d["arrival"], onset=on, T=T, times=times[:T]))
    return views


def frame_steps(views, J, K):
    """Per view: (J+1,) real times of frames onset-1 .. onset-1+J (relative to the last pre-contrast frame) and the NCA step of each
    (K steps per 0.5 s, so a 1 s gap gets 2K steps)."""
    tv, sv = [], []
    for v in views:
        on = v["onset"]
        seg = v["times"][on - 1:on + J]
        assert on >= 1 and len(seg) == J + 1, f"frames {on - 1}..{on - 1 + J} beyond {len(v['times'])}"
        t = seg - seg[0]
        s = np.round(t / FRAME_S * K).astype(int)
        assert np.allclose(s * FRAME_S / K, t, atol=0.01), f"frame times {t} are not on the {FRAME_S} s grid"
        tv.append(t); sv.append(s)
    return tv, sv


def setup(case, phase, K, dev):
    """Everything the trainers need for one compartment ('artery' or 'vein')."""
    which, label = ("artery_domain", 1) if phase == "artery" else ("vein_domain", 2)
    d = load_compartment(case, which, label)
    grid, pts, z = d["grid"], d["pts"], d["z"]
    n = len(pts)
    if phase == "artery":
        seed_np = np.linalg.norm(pts - z["carotid_root"], axis=1) <= SEED_MM
    else:
        seed_np = pts[:, 2] <= pts[:, 2].min() + OUTFLOW_BAND_MM
    assert seed_np.any(), "no seed voxels"
    dseed = cKDTree(pts[seed_np]).query(pts)[0].astype(np.float32) / 100.0
    static = torch.as_tensor(np.stack([np.clip(d["sdist"] / 30.0, -1, 1), dseed], 1), device=dev)
    tabs = neighbor_tables(grid, d["idx"])
    ops = build_operators(tabs, n, dev)
    tabs = to_device(tabs, dev)
    cams = [tuple(z["cams"][i]) for i in (0, 1)]
    views = load_views(case, z)
    J = min(v["T"] - (v["onset"] - 1) - 1 for v in views)
    tgt = []
    for v in (0, 1):
        fr = [views[v]["onset"] - 1 + j for j in range(J + 1)]
        tgt.append(torch.as_tensor(np.clip(views[v]["dark"][fr] - views[v]["dark"][fr[0]][None], 0, None).astype(np.float32), device=dev))
    proj = Projector(pts, grid.step, cams, device=dev)
    reach = [proj.footprint(v) for v in (0, 1)]
    art = [torch.as_tensor(views[v]["artery"], device=dev).bool() for v in (0, 1)]
    vpx = [vp & ~a for vp, a in zip(vein_pixels(case, cams, dev), art)]
    return dict(d=d, grid=grid, pts=pts, n=n, seed=torch.as_tensor(seed_np, device=dev), n_seed=int(seed_np.sum()), static=static,
                tabs=tabs, ops=ops, cams=cams, views=views, J=J, tgt=tgt, proj=proj, reach=reach, art=art, vpx=vpx)


def vein_pixels(case, cams, dev):
    """Pixels the vein compartment projects to (none without a vein domain)."""
    if case.file("vein_domain") is None:
        return [torch.zeros((512, 512), dtype=torch.bool, device=dev) for _ in (0, 1)]
    v = load_compartment(case, "vein_domain", 2)
    pr = Projector(v["pts"], v["grid"].step, cams, device=dev)
    return [pr.footprint(k) for k in (0, 1)]


def common_npz(S):
    z = S["d"]["z"]
    return dict(domain_idx=S["d"]["idx"].astype(np.int32), grid_lo=S["grid"].lo, grid_hi=S["grid"].hi, grid_step=S["grid"].step,
                carotid_root=z["carotid_root"], carotid_side=int(z["carotid_side"]))
