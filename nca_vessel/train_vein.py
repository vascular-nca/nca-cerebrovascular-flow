"""Stage 2: venous NCA fed by the frozen arterial NCA through a tissue compartment, then the stitched artery + vein rollout.

  arteries  the stage-1 model, rolled out at every step (frozen)
  tissue    6 mm brain parcels (brain = signed distance to the brain surface >= 2 mm). Parcel input = distance-weighted mean of the distal
            arteries within 20 mm; two tissue stages with a fitted per-parcel time constant, two venule stages with a shared constant.
            Parcel outflow enters the vein voxels within 8 mm (weights sum to 1 per parcel; a parcel with no vein nearby drains to the
            nearest vein voxel).
  veins     VeinNCA on every vein voxel of the injected-side domain. Static inputs: distance to the brain surface, graph distance to the
            outflow (lowest 3 mm of each connected vein piece), vessel radius.
  image     1 - exp(-k_v * (ray sum of vein contrast + ray sum of blood volume * tissue concentration))
  loss      squared error on frames 1..J: vein-only pixels 50, pixels covered by the arteries 0, brain pixels 5, other pixels 0.05;
            + 0.01 * smoothness of the tissue parameters between neighboring parcels.
Restarts at the next learning rate if the venous contrast collapses (mean attenuation < 1e-4 or a flat loss after iteration 200) or NaN.

Outputs in --out: <pid>_vein.{pt,json}, <pid>_vein_pred.npz, and the stitched result <pid>_stitch_pred.npz (attenuation of every
artery + vein voxel at the DSA frames, rendered lat / PA images) and <pid>_stitch_smooth_pred.npz (every --smooth_stride steps).
Usage: python -m nca_vessel.train_vein case.json --out outputs/<pid> [--wandb_project nca-vessel]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .case import BG_W, FRAME_S, Case, common_npz, frame_steps, setup
from .geometry import project_points, sub_offsets
from .model import GATE_THR, ArteryNCA, Tissue, VeinNCA
from .sampling import cell_lookup, local_radius

G = 512
W_VEIN, W_BRAIN, LAM_SMOOTH = 50.0, 5.0, 0.01
BRAIN_MM, PARCEL_MM, FEED_MM, FEED_SCALE, DRAIN_MM, DRAIN_SCALE = 2.0, 6.0, 20.0, 8.0, 8.0, 4.0
RADIUS_REF_V, EDGE_MM = 3.0, 0.875
DISTAL_LABELS = (5, 6, 9, 10, 17, 18, 21)            # SemanticVessel: M2+ (R, L), A2+ (R, L), P2+ (R, L), other artery


def sparse(rows, cols, vals, shape, dev):
    return torch.sparse_coo_tensor(np.vstack([rows, cols]), np.asarray(vals, np.float32), shape, device=dev).coalesce().to_sparse_csr()


def build_veins(pts):
    """Vein graph (neighbors within EDGE_MM) directed toward the outflow = lowest 3 mm of each connected piece.
    -> (i, j) edges with flow from j into i, distance to the outflow per voxel."""
    n = len(pts)
    pairs = cKDTree(pts).query_pairs(r=EDGE_MM, output_type="ndarray")
    w = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    graph = coo_matrix((np.r_[w, w], (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(n, n)).tocsr()
    _, comp = connected_components(graph, directed=False)
    low = np.full(comp.max() + 1, np.inf)
    np.minimum.at(low, comp, pts[:, 2])
    seeds = np.flatnonzero(pts[:, 2] <= low[comp] + 3.0)
    dist = dijkstra(graph, indices=seeds, directed=False, min_only=True)
    i, j = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    up = dist[j] > dist[i] + 1e-6
    return i[up], j[up], dist


def nearby_weights(query, sources, radius, scale):
    """For each query point: normalized exp(-d / scale) weights of the sources within radius. -> rows, cols, vals, has_any."""
    hits = cKDTree(sources).query_ball_point(query, r=radius)
    rows = np.concatenate([np.full(len(h), q) for q, h in enumerate(hits)] or [np.zeros(0, int)]).astype(np.int64)
    cols = np.concatenate([np.array(h, np.int64) for h in hits] or [np.zeros(0, int)]).astype(np.int64)
    w = np.exp(-np.linalg.norm(query[rows] - sources[cols], axis=1) / scale)
    tot = np.bincount(rows, weights=w, minlength=len(query))
    return rows, cols, (w / tot[rows]).astype(np.float32), np.array([len(h) > 0 for h in hits])


def build_tissue(brain_sdist, g, dev, cams):
    """6 mm parcels of brain cells (>= 2 mm inside the brain surface), each cell splatted onto the detector with 8 sub-points."""
    brain = np.flatnonzero(brain_sdist >= BRAIN_MM)
    pts = g.points_of(brain)
    block = np.floor((pts - g.lo) / PARCEL_MM).astype(np.int64)
    _, parcel = np.unique(block, axis=0, return_inverse=True)
    parcel = parcel.ravel()
    n = int(parcel.max()) + 1
    size = np.bincount(parcel, minlength=n).astype(np.float32)
    pos = np.stack([np.bincount(parcel, weights=pts[:, k], minlength=n) / size for k in range(3)], 1)
    keep = size * g.step ** 3 >= 0.25 * PARCEL_MM ** 3
    remap = np.full(n, -1); remap[keep] = np.arange(int(keep.sum()))
    in_kept = remap[parcel] >= 0
    pts, parcel = pts[in_kept], remap[parcel[in_kept]]
    npk = int(keep.sum())
    mats = []
    for cam in cams:
        keys = []
        for o in sub_offsets(g.step):
            pix, _ = project_points(pts + o, cam, G)
            ok = pix >= 0
            keys.append(pix[ok].astype(np.int64) * npk + parcel[ok])
        u, cnt = np.unique(np.concatenate(keys), return_counts=True)
        mats.append(sparse(u // npk, u % npk, cnt.astype(np.float32) / 8.0, (G * G, npk), dev))
    print(f"tissue: {len(pts)} brain cells in {npk} parcels", flush=True)
    return pos[keep], mats


def vein_setup(case, K, dev, artery_dir):
    S, SA = setup(case, "vein", K, dev), setup(case, "artery", K, dev)
    assert S["J"] == SA["J"]
    J, n, pts, g = S["J"], S["n"], S["pts"], S["grid"]
    _, sv = frame_steps(SA["views"], J, K)
    dmax = int(np.abs(sv[0] - sv[1]).max())
    assert dmax <= 2, f"views a / b on different steps: {sv}"     # DICOM frame times jitter by a few ms; > 2 steps is a real mismatch
    steps = [int(s) for s in sv[0]]                               # steps[0] = 0 (baseline), steps[j] = frame j
    T = steps[-1]

    za = np.load(artery_dir / f"{case.pid}_artery_pred.npz")
    zs = [int(s) for s in za["step"]]
    assert set(steps[1:]) <= set(zs), f"arterial saved steps {zs} vs {steps[1:]}"
    Ta = max(T, zs[-1])
    ck = torch.load(artery_dir / f"{case.pid}_artery.pt", map_location=dev)
    ma = ArteryNCA().to(dev); ma.load_state_dict(ck["model"]); ma.eval()
    with torch.no_grad():
        att_a = torch.stack(ma.rollout(SA["static"], SA["seed"], SA["tabs"], SA["ops"], Ta, set(range(1, Ta + 1)), train=False, use_ckpt=False))
    att_a = torch.cat([torch.zeros_like(att_a[:1]), att_a])       # index = step 0..Ta
    err = float(np.abs(att_a[zs].cpu().numpy() - za["att_steps"].astype(np.float32)).max())
    print(f"arterial rollout vs its saved prediction: max |diff| = {err:.2e}", flush=True)
    assert err < 1e-2
    att_a = att_a[:T + 1]

    img = nib.load(case.file("semantic_labels"))
    arr = np.asarray(img.dataobj)
    distal_labels = case.cfg.get("distal_labels", DISTAL_LABELS)
    vein_label = case.cfg.get("vein_label", 22)
    distal = np.flatnonzero(np.isin(cell_lookup(img, arr, SA["pts"]).astype(int), distal_labels))
    radius = cell_lookup(img, local_radius(arr == vein_label, np.array(img.header.get_zooms()[:3], float)), pts).astype(np.float32).clip(0.5) / RADIUS_REF_V
    v_i, v_j, dist = build_veins(pts)
    S["static"] = torch.as_tensor(np.stack([np.clip(S["d"]["sdist"] / 30.0, -1, 1), dist.astype(np.float32) / 100.0, np.log(radius)], 1), device=dev)

    brain_sdist = np.load(case.file("brain_sdist")).astype(np.float32).ravel()
    assert brain_sdist.size == g.n, f"brain_sdist has {brain_sdist.size} cells, the vein grid {g.n}"
    parcel_pos, tissue_px = build_tissue(brain_sdist, g, dev, S["cams"])
    np_ = len(parcel_pos)
    fr, fc, fv, _ = nearby_weights(parcel_pos, SA["pts"][distal], FEED_MM, FEED_SCALE)
    feed = sparse(fr, fc, fv, (np_, len(distal)), dev)
    with torch.no_grad():
        inp = torch.sparse.mm(feed, att_a[:, torch.as_tensor(distal, device=dev)].T).T
    rows, cols, vals, has_vein = nearby_weights(parcel_pos, pts, DRAIN_MM, DRAIN_SCALE)
    lonely = np.flatnonzero(~has_vein)
    nearest = cKDTree(pts).query(parcel_pos[lonely])[1]
    W = sparse(np.r_[cols, nearest], np.r_[rows, lonely], np.r_[vals, np.ones(len(lonely), np.float32)], (n, np_), dev)
    assert abs(float(torch.sparse.mm(W, torch.ones(np_, 1, device=dev)).sum()) - np_) < 1e-2 * np_, "drain weights must sum to 1 per parcel"

    cover, vein_px, brain_px = [], [], []
    for v in (0, 1):
        A = ndimage.binary_dilation(S["art"][v].cpu().numpy() | SA["reach"][v].cpu().numpy(), iterations=1)
        cover.append(A)
        vein_px.append(S["vpx"][v].cpu().numpy() & ~A)
        tissue_any = (torch.sparse.mm(tissue_px[v], torch.ones(np_, 1, device=dev))[:, 0] > 0).reshape(G, G).cpu().numpy()
        brain_px.append(tissue_any & ~A & ~vein_px[-1])
    S.update(SA=SA, att_a=att_a, ck_a=ck, inp=inp, W=W, parcel_pos=parcel_pos, tissue_px=tissue_px, cover=cover, vein_px=vein_px,
             brain_px=brain_px, steps=steps, T_rt=T,
             info=dict(n_parcels=np_, n_distal=int(len(distal)), parcels_without_near_vein=int(len(lonely)), max_parcel_input=round(float(inp.max()), 4)))
    return S


class VeinFit:
    def __init__(self, S, K, init_scale, dev):
        self.S, self.K = S, K
        self.model = VeinNCA(n_static=3).to(dev)
        with torch.no_grad():
            self.model.l2.weight.mul_(init_scale); self.model.l2.bias.mul_(init_scale)
        self.tissue = Tissue(S["parcel_pos"].shape[0], dev)
        self.log_k = torch.nn.Parameter(torch.full((2,), float(np.log(0.3)), device=dev))

    def roll(self, train, use_ckpt=True, at=None):
        S = self.S
        parcel_out, tis = self.tissue(S["inp"], self.K, S["steps"][1:])
        at = set(S["steps"][1:]) if at is None else at
        return self.model.rollout(S["static"], S["W"], parcel_out, self.K, S["tabs"], S["ops"], S["T_rt"], at, train=train, use_ckpt=use_ckpt), tis

    def images(self, att_list, tis):
        S, b = self.S, torch.exp(self.tissue.log_b)
        out = []
        for v in (0, 1):
            frames = []
            for x, c in zip(att_list, tis):
                s = S["proj"].render(x, v, "sum") + torch.sparse.mm(S["tissue_px"][v], (b * c)[:, None])[:, 0].reshape(G, G)
                frames.append(1 - torch.exp(-torch.exp(self.log_k[v]) * s))
            out.append(torch.stack(frames))
        return out


def vein_loss(S, pred, w):
    tf = list(range(1, S["J"] + 1))
    per = [(((pred[v] - S["tgt"][v][tf]) ** 2) * w[v]).mean(dim=(1, 2)) for v in (0, 1)]
    return sum(per[v].mean() for v in (0, 1)) / 2


def vein_weights(S, dev):
    w = []
    for v in (0, 1):
        x = np.where(S["vein_px"][v], W_VEIN, np.where(S["cover"][v], 0.0, np.where(S["brain_px"][v], W_BRAIN, BG_W * S["reach"][v].cpu().numpy())))
        w.append(torch.as_tensor(x.astype(np.float32), device=dev))
    return w


def train(S, w, a, lr, dev, log):
    torch.manual_seed(0)
    F = VeinFit(S, a.K, a.init_scale, dev)
    nca_params, tis_params = list(F.model.parameters()) + [F.log_k], list(F.tissue.parameters())
    opt = torch.optim.Adam([dict(params=nca_params, lr=lr), dict(params=tis_params, lr=a.lr_tissue)])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, 0.05 + 0.95 * i / max(a.warmup, 1)))
    pairs = torch.as_tensor(cKDTree(S["parcel_pos"]).query_pairs(r=PARCEL_MM * 1.05, output_type="ndarray"), device=dev)
    t0, recent, low = time.time(), [], 0
    for it in range(1, a.iters + 1):
        opt.zero_grad()
        att, tis = F.roll(True)
        tr = vein_loss(S, F.images(att, tis), w)
        tl, tb = F.tissue.log_tau, F.tissue.log_b
        smooth = ((tl[pairs[:, 0]] - tl[pairs[:, 1]]) ** 2).mean() + ((tb[pairs[:, 0]] - tb[pairs[:, 1]]) ** 2).mean()
        loss = tr + LAM_SMOOTH * smooth
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nca_params, 1.0); torch.nn.utils.clip_grad_norm_(tis_params, 5.0)
        opt.step(); sched.step()
        log(dict(it=it, train_loss_batch=float(tr), smooth=float(smooth)))
        if it == 1 or it % 50 == 0:
            with torch.no_grad():
                att_e, tis_e = F.roll(False, False)
                tr_e = vein_loss(S, F.images(att_e, tis_e), w)
                st = torch.stack(att_e)
                m_att, active = float(st.mean()), float((st >= GATE_THR).any(0).float().mean())
            log(dict(eval_train_loss=float(tr_e), mean_att=m_att, frac_active_any=active))
            recent = (recent + [(float(tr_e), m_att)])[-4:]
            flat = len(recent) == 4 and (max(r[0] for r in recent) - min(r[0] for r in recent)) < 1e-3 * max(r[0] for r in recent) \
                and (max(r[1] for r in recent) - min(r[1] for r in recent)) < 1e-5
            low = (low + 1) if (it > 200 and (m_att < a.collapse_att or flat)) else 0
            print(f"lr {lr} it {it:5d} ({(time.time() - t0) / it:.2f} s/it) train {float(tr_e):.5f} mean att {m_att:.4f} active {active:.3f}", flush=True)
            if low >= 3 or not np.isfinite(float(tr_e)):
                return None, f"collapsed at it {it} (mean att {m_att:.2e}, flat {flat}, finite {np.isfinite(float(tr_e))})"
    return F, None


def stitch(S, F, out, pid, K, smooth_stride):
    """Arteries + veins on one voxel list; images = 1 - exp(-(artery ray sum * k_a + vein/tissue optical depth))."""
    SA, g, steps, T, n = S["SA"], S["grid"], S["steps"], S["T_rt"], S["n"]
    dev = S["static"].device
    with torch.no_grad():
        every, tis_e = F.roll(False, False, set(range(1, T + 1)))
        att_v = torch.stack(every)
        pred = F.images([att_v[s - 1] for s in steps[1:]], tis_e)
    att_a_np, att_v_np = S["att_a"].cpu().numpy(), np.concatenate([np.zeros((1, n), np.float32), att_v.cpu().numpy()])
    idx_a = np.ravel_multi_index(tuple(np.round((SA["pts"] - g.lo) / g.step).astype(int).T), g.shape)
    idx_v = S["d"]["idx"].astype(np.int64)
    keep_v = ~np.isin(idx_v, idx_a)
    dom_idx = np.concatenate([idx_a, idx_v[keep_v]]).astype(np.int64)
    att = np.clip(np.concatenate([att_a_np, att_v_np[:, keep_v]], 1), 0.0, 1.0)
    k_a = torch.exp(S["ck_a"]["log_k"].to(dev))
    img = []
    with torch.no_grad():
        for v in (0, 1):
            sa = torch.stack([SA["proj"].render(S["att_a"][t] * k_a[v], v, "sum") for t in steps])
            vein_sum = torch.stack([torch.zeros((G, G), device=dev)] + [-torch.log1p(-p.clamp(max=1 - 1e-6)) for p in pred[v]])
            img.append((1 - torch.exp(-(sa + vein_sum))).cpu().numpy())
    z = S["d"]["z"]
    common = dict(domain_idx=dom_idx.astype(np.int32), grid_lo=g.lo, grid_hi=g.hi, grid_step=g.step, carotid_root=z["carotid_root"],
                  carotid_side=int(z["carotid_side"]), n_artery=len(idx_a))
    np.savez_compressed(out / f"{pid}_stitch_pred.npz", att=att[steps[1:]].astype(np.float16), lat=img[0].astype(np.float16), pa=img[1].astype(np.float16),
                        step=np.array(steps[1:]), **common)
    sel = np.arange(smooth_stride, T + 1, smooth_stride)
    np.savez_compressed(out / f"{pid}_stitch_smooth_pred.npz", att=att[sel].astype(np.float16), time_s=sel * FRAME_S / K, **common)
    return att_v, pred, tis_e


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--out", required=True)
    ap.add_argument("--artery_dir", default=None, help="folder with the stage-1 outputs (default: --out)")
    ap.add_argument("--iters", type=int, default=1500); ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--lrs", type=float, nargs="+", default=[6e-4, 3e-4, 1.5e-4]); ap.add_argument("--lr_tissue", type=float, default=5e-3)
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--init_scale", type=float, default=0.01)
    ap.add_argument("--collapse_att", type=float, default=1e-4)
    ap.add_argument("--smooth_stride", type=int, default=16, help="save the stitched rollout every this many steps (16 = 1/16 s at K 128)")
    ap.add_argument("--wandb_project", default=None)
    a = ap.parse_args(argv)
    case = Case(a.case)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = vein_setup(case, a.K, dev, Path(a.artery_dir or a.out))
    w = vein_weights(S, dev)
    print(f"{case.pid} veins: {S['n']} voxels, J={S['J']}, steps {S['steps']}, {json.dumps(S['info'])}", flush=True)
    F, tried = None, []
    for lr in a.lrs:
        run = None
        if a.wandb_project:
            import wandb
            run = wandb.init(project=a.wandb_project, name=f"{case.pid}_vein_lr{lr:g}", reinit=True,
                             config=dict(vars(a), lr=lr, pid=case.pid, n_voxels=S["n"], J=S["J"], **S["info"], slurm_job_id=os.environ.get("SLURM_JOB_ID")))
        F, why = train(S, w, a, lr, dev, run.log if run else (lambda d: None))
        tried.append(dict(lr=lr, failed=why))
        if run:
            run.finish(exit_code=0 if F else 3)
        if F is not None:
            break
        print(f"lr {lr}: {why}; next lr", flush=True)
    if F is None:
        print(f"venous model collapsed at every learning rate: {tried}", flush=True)
        sys.exit(3)
    att_v, pred, tis_e = stitch(S, F, out, case.pid, a.K, a.smooth_stride)
    with torch.no_grad():
        tr_e = float(vein_loss(S, pred, w))
    torch.save(dict(model=F.model.state_dict(), log_k=F.log_k.detach().cpu(), tissue=F.tissue.state_dict()), out / f"{case.pid}_vein.pt")
    np.savez_compressed(out / f"{case.pid}_vein_pred.npz", att=torch.stack([att_v[s - 1] for s in S["steps"][1:]]).cpu().numpy().astype(np.float32),
                        tissue=tis_e.cpu().numpy().astype(np.float32), parcel_pos=S["parcel_pos"], step=np.array(S["steps"][1:]), **common_npz(S))
    tau = torch.exp(F.tissue.log_tau).detach()
    (out / f"{case.pid}_vein.json").write_text(json.dumps(dict(
        pid=case.pid, K=a.K, J=S["J"], steps=S["steps"], lr=tried[-1]["lr"], lrs_tried=tried, lr_tissue=a.lr_tissue, n_voxels=S["n"],
        train_loss=tr_e, info=S["info"], tissue_transit_s_median=round(float(2 * tau.median()) * FRAME_S, 3)), indent=1))
    print(f"saved; vein train loss {tr_e:.5f}", flush=True)


if __name__ == "__main__":
    main()
