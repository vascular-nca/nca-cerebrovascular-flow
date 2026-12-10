"""Shared loaders and geometry for the ISLES'24 baseline comparison (priors.py, curves.py).

World convention as everywhere in the repo: world = A[:3, :3] @ (ijk - (shape - 1) / 2), z superior. Detector grid 512 x 512.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, label as cc_label, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nca_vessel.case import Case                                          # noqa: E402
from nca_vessel.dsa import pool                                           # noqa: E402
from nca_vessel.geometry import project                                   # noqa: E402

GRID, HALF_S, SEED_MM = 512, 0.5, 3.0
DARK_SCALE = 2000.0
PEAK_FRAC = 0.05                 # a back-projected pixel needs a peak >= 5% of the 99th percentile of the hit pixels' peaks


# ---------------------------------------------------------------- domain, NCA and DSA

def grid_points(z, idx=None):
    lo, step = np.array(z["grid_lo"], float), float(z["grid_step"])
    shape = np.round((np.array(z["grid_hi"], float) - lo) / step).astype(int) + 1
    idx = z["domain_idx"] if idx is None else idx
    return lo + np.stack(np.unravel_index(np.asarray(idx).astype(np.int64), shape), 1) * step


def load(case_path, pred_path, n_artery=None):
    """-> case, artery points (stitch column order), seed mask, domain npz, NCA arterial concentration (T, n) and times (s after the
    last pre-contrast frame, t = 0 row of zeros prepended)."""
    case = Case(case_path)
    z = np.load(case.file("artery_domain"))
    sp = np.load(pred_path)
    na = int(sp["n_artery"]) if n_artery is None else int(n_artery)
    pts = grid_points(sp, sp["domain_idx"][:na])
    seed = np.linalg.norm(pts - np.asarray(z["carotid_root"], float), axis=1) <= SEED_MM
    att = sp["att"][:, :na].astype(np.float32)
    # files without time_s store every NCA step (K = 128 steps per 0.5 s)
    t = np.asarray(sp["time_s"], float) if "time_s" in sp.files else (np.arange(att.shape[0]) + 1) * HALF_S / 128
    assert len(t) == att.shape[0]
    return case, pts, seed, z, np.vstack([np.zeros((1, na), np.float32), att]), np.r_[0.0, t]


def run_npz(case, run):
    return np.load(case.file("dsa_dir") / f"{run}.npz")


def frame_times(d):
    return np.asarray(d["times_s"], float) if "times_s" in d.files else np.arange(int(d["n_frames"])) * HALF_S


def dsa_views(case, z):
    """Per run: camera, 3x3-mean darkness from the last pre-contrast frame on (baseline subtracted, >= 0), times (s after that frame)."""
    runs = [str(r) for r in z["runs"]]
    out = {}
    for run in ("a", "b"):
        d = run_npz(case, run)
        on = int(d["onset_idx"])
        dark = d["darkness"].astype(np.float32)[on - 1:]
        dark3 = np.stack([uniform_filter(f, size=3, mode="nearest") for f in dark])
        times = frame_times(d)
        out[run] = dict(cam=tuple(z["cams"][runs.index(run)]), curves=np.clip(dark3 - dark3[0:1], 0, None), t=times[on - 1:] - times[on - 1])
    return out


def pixels(pts, cam):
    r, c, _ = project(pts, cam)
    ri, ci = np.round(r).astype(int), np.round(c).astype(int)
    return ri, ci, (ri >= 0) & (ri < GRID) & (ci >= 0) & (ci < GRID)


def half_max(curves, t):
    """curves (T, N) -> (arrival s, peak): first time the curve reaches half its peak, linear between samples; NaN if peak <= 0."""
    c = np.asarray(curves, np.float64)
    pk = c.max(0)
    above = c >= 0.5 * pk[None, :]
    k = np.argmax(above, 0)
    n = np.arange(c.shape[1])
    km = np.maximum(k - 1, 0)
    c0, c1 = c[km, n], c[k, n]
    f = np.where((k > 0) & (c1 > c0), (0.5 * pk - c0) / np.maximum(c1 - c0, 1e-12), 0.0)
    arr = np.where(k > 0, t[km] + f * (t[k] - t[km]), t[0])
    return np.where(pk > 0, arr, np.nan), pk


def backprojection(pts, views):
    """DSA back-projection: each voxel takes the half-max arrival of its pixel's 3x3-mean DSA curve in each view (pixels with a weak
    peak dropped), mean of the two views. Defines the DSA clock of the priors."""
    bp = []
    for V in views.values():
        ri, ci, ok = pixels(pts, V["cam"])
        pix = np.where(ok, ri * GRID + ci, 0)
        flat = V["curves"].reshape(V["curves"].shape[0], -1)
        hit = np.unique(pix[ok])
        pa, ppk = half_max(flat[:, hit], V["t"])
        thr = PEAK_FRAC * np.percentile(ppk, 99)
        img = np.full(GRID * GRID, np.nan)
        img[hit] = np.where(ppk >= thr, pa, np.nan)
        bp.append(np.where(ok, img[pix], np.nan))
    bp = np.stack(bp)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(bp).any(0), np.nanmean(bp, 0), np.nan)


def seed_curves(pts, seed, views):
    """Mean DSA curve at the pixels of the seed voxels, per view: [(curve, t), ...]."""
    out = []
    for V in views.values():
        ri, ci, ok = pixels(pts[seed], V["cam"])
        out.append((V["curves"][:, ri[ok], ci[ok]].mean(1), V["t"]))
    return out


def correct(a):
    """Raw DSA frame -> detector orientation of the camera model (as the dataset builder)."""
    return np.rot90(a, k=1)[::-1, :]


def raw_view(case, raw_dir, pid, run):
    """Unclipped (baseline - I) / 2000 on the 512 grid from the last pre-contrast frame on (that frame subtracted), times (s after it).
    Runs with no pre-contrast frame (an all-zero frame was prepended in the dataset): baseline = 90th percentile over time."""
    frames = np.asarray(nib.load(Path(raw_dir) / f"{pid}_{run}_0000.nii.gz").dataobj, dtype=np.float32)
    d = run_npz(case, run)
    on, nd, T = int(d["onset_idx"]), int(d["n_frames"]), frames.shape[2]
    prepended = nd == T + 1
    assert prepended or nd == T, f"{pid} {run}: dataset {nd} frames vs raw {T}"
    times = frame_times(d)
    text = binary_dilation((frames.min(axis=2) < 300) | (frames.max(axis=2) > 3300), iterations=3)
    if prepended:
        base = np.percentile(frames, 90, axis=2)
        lin = [np.zeros((GRID, GRID), np.float32)]
    else:
        base = np.median(frames[:, :, :on], axis=2)
        lin = []
    for k in range(T):
        lin.append(pool(correct(np.where(text, 0.0, (base - frames[:, :, k]) / DARK_SCALE)), GRID))
    lin = np.stack(lin)
    k0 = on - 1
    return dict(lin=lin[k0:] - lin[k0:k0 + 1], t=times[k0:] - times[k0], text=pool(correct(text.astype(np.float32)), GRID) > 0,
                prepended=bool(prepended), onset=on)


def lateral_run(views, pts):
    """The run in which a 10 mm left-right step projects shortest is the lateral view."""
    c0 = pts.mean(0)
    step = {}
    for run, v in views.items():
        r, c, _ = project(np.stack([c0, c0 + [10, 0, 0]]), v["cam"])
        step[run] = float(np.hypot(r[1] - r[0], c[1] - c[0]))
    return min(step, key=step.get)


# ---------------------------------------------------------------- territories (CTA)

TISSUE_HU = (0.0, 90.0)
NEAR_MM = 25.0                   # tissue must lie within this distance of an intracranial artery label
STRIDE = 2                       # CTA voxel subsampling for territory geometry
FOOT_DIL = 2                     # footprint dilation (px)
SKULL_MARGIN_MM, SKULL_DIL = 3.0, 4


def groups(inj):
    """SemanticVessel arterial groups (R classes odd for paired vessels, L even; VA R = 12, L = 13, BA = 14)."""
    i, c = (0, 1) if inj == "R" else (1, 0)
    return {"MCA_ipsi": [(3, 4)[i], (5, 6)[i]], "ACA_ipsi": [(7, 8)[i], (9, 10)[i]], "ACA_contra": [(7, 8)[c], (9, 10)[c]],
            "MCA_contra": [(3, 4)[c], (5, 6)[c]], "PCA_ipsi": [(15, 16)[i], (17, 18)[i], (19, 20)[i]],
            "PCA_contra": [(15, 16)[c], (17, 18)[c], (19, 20)[c]], "VB": [12, 13, 14]}


def midline(seg_img):
    """Midline x (mean of the two ICA centroids) and the sign of each side: -> (midline_x, {1: sign_R, 2: sign_L})."""
    arr = np.asarray(seg_img.dataobj).astype(np.int16)
    A = seg_img.affine
    center = (np.array(seg_img.shape) - 1) / 2.0
    ica = {lab: (A[:3, :3] @ (np.argwhere(arr == lab) - center).T).T.mean(0) for lab in (1, 2)}
    mid = float((ica[1][0] + ica[2][0]) / 2)
    return mid, {lab: int(np.sign(ica[lab][0] - mid)) for lab in (1, 2)}


def territories(cta_img, seg_img, inj, midline_x, inj_sign):
    """Arterial territories: intracranial soft tissue (0-90 HU, within NEAR_MM of an artery, inside the bone-bounded cavity, largest
    piece) joins the nearest arterial group on its own side of the midline (VB either side). -> {group: dict(tissue, vessel) world
    points}, info with z_cut (skull-base plane: 10th percentile z of the injected M1 minus SKULL_MARGIN_MM)."""
    assert cta_img.shape == seg_img.shape and np.allclose(cta_img.affine, seg_img.affine, atol=1e-3)
    s = STRIDE
    hu = np.asarray(cta_img.dataobj, dtype=np.float32)[::s, ::s, ::s]
    seg = np.asarray(seg_img.dataobj).astype(np.int16)[::s, ::s, ::s]
    A = cta_img.affine[:3, :3]
    vox = np.sqrt((A ** 2).sum(0)) * s
    center = (np.array(cta_img.shape) - 1) / 2.0
    G = groups(inj)
    names = list(G)
    gid = np.zeros(seg.shape, np.int8)
    for k, n in enumerate(names, 1):
        gid[np.isin(seg, G[n])] = k
    ijk_all = np.indices(seg.shape).reshape(3, -1).T * s
    xw = (A[0] @ (ijk_all - center).T).reshape(seg.shape)
    ipsi_side = np.sign(xw - midline_x) == inj_sign
    ipsi_ids = [k for k, n in enumerate(names, 1) if n.endswith("_ipsi") or n == "VB"]
    contra_ids = [k for k, n in enumerate(names, 1) if n.endswith("_contra") or n == "VB"]
    owner = np.zeros(seg.shape, np.int8)
    dist = np.full(seg.shape, np.inf, np.float32)
    for ids, side in ((ipsi_ids, ipsi_side), (contra_ids, ~ipsi_side)):
        d, ind = distance_transform_edt(~np.isin(gid, ids), sampling=vox, return_indices=True)
        o = gid[ind[0], ind[1], ind[2]]
        owner[side] = o[side]
        dist[side] = d[side]
    zax = int(np.argmax(np.abs(A[2, :])))
    bone = hu > 300
    cav = np.zeros_like(bone)
    for k in range(bone.shape[zax]):
        sl = [slice(None)] * 3
        sl[zax] = k
        cav[tuple(sl)] = binary_fill_holes(bone[tuple(sl)])
    cav &= ~binary_dilation(bone, iterations=1)
    tissue = (hu >= TISSUE_HU[0]) & (hu <= TISSUE_HU[1]) & (dist <= NEAR_MM) & cav & (seg == 0)
    lab, nl = cc_label(tissue)
    if nl > 1:
        sz = np.bincount(lab.ravel())
        sz[0] = 0
        tissue = lab == int(np.argmax(sz))

    def world(mask):
        return (A @ (np.argwhere(mask) * s - center).T).T

    out = {n: dict(tissue=world(tissue & (owner == k)), vessel=world(gid == k)) for k, n in enumerate(names, 1)}
    out["ICA_ipsi"] = dict(tissue=np.zeros((0, 3)), vessel=world(seg == (1 if inj == "R" else 2)))
    m1 = world(seg == (3 if inj == "R" else 4))
    assert world(np.isin(seg, [5, 6]))[:, 2].mean() > out["ICA_ipsi"]["vessel"][:, 2].mean(), "world z is not superior"
    veins = world(seg == 22)
    return out, dict(z_cut=float(np.percentile(m1[:, 2], 10) - SKULL_MARGIN_MM)), veins


def cone_weight(pts, cam):
    """Detector pixel-sum per unit mass at each point: lambda^2 / cos(theta) / pixel area."""
    s, t00, du, dv = cam
    nrm = np.cross(du, dv)
    a_px = np.linalg.norm(nrm)
    n = nrm / a_px
    rel = pts - s
    rn = rel @ n
    lam = ((t00 - s) @ n) / rn
    cos = np.abs(rn) / np.linalg.norm(rel, axis=1)
    return lam ** 2 / cos / a_px


def footprint(pts, cam, dil=FOOT_DIL):
    ri, ci, ok = pixels(pts, cam)
    m = np.zeros((GRID, GRID), bool)
    m[ri[ok], ci[ok]] = True
    return binary_dilation(m, iterations=dil) if dil else m


def regions(terr, info, cam, text, art_pts):
    """Pixel regions of one view: tot = projected territories above the skull base; mca = injected-MCA territory not overlapped by any
    other territory. Both exclude the skull base (everything below z_cut, dilated) and burned-in text."""
    z_cut = info["z_cut"]
    low = [terr["ICA_ipsi"]["vessel"], art_pts[art_pts[:, 2] < z_cut]]
    for n in terr:
        for k in ("tissue", "vessel"):
            p = terr[n][k]
            if len(p):
                low.append(p[p[:, 2] < z_cut])
    skull = np.zeros((GRID, GRID), bool)
    for p in low:
        if len(p):
            skull |= footprint(p, cam)
    skull = binary_dilation(skull, iterations=SKULL_DIL)
    foot = {}
    for n in terr:
        p = np.vstack([terr[n]["tissue"], terr[n]["vessel"]])
        if len(p) and n != "ICA_ipsi":
            foot[n] = footprint(p[p[:, 2] >= z_cut], cam)
    tot = np.zeros_like(skull)
    for m in foot.values():
        tot |= m
    tot &= ~skull & ~text
    others = np.zeros_like(skull)
    for n, m in foot.items():
        if n != "MCA_ipsi":
            others |= m
    return dict(tot=tot, mca=foot["MCA_ipsi"] & ~others & ~skull & ~text)


def interp_frames(curves, t_src, t_dst):
    """(T_src, n) -> (T_dst, n), linear in time, 0 before t_src[0], held after the end."""
    out = np.empty((len(t_dst), curves.shape[1]), np.float32)
    idx = np.searchsorted(t_src, t_dst)
    for j, t in enumerate(t_dst):
        k = idx[j]
        if k <= 0:
            out[j] = curves[0] if t >= t_src[0] else 0
        elif k >= len(t_src):
            out[j] = curves[-1]
        else:
            f = (t - t_src[k - 1]) / (t_src[k] - t_src[k - 1])
            out[j] = (1 - f) * curves[k - 1] + f * curves[k]
    return out


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1))
