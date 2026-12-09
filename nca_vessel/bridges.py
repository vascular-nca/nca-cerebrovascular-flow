"""Tube bridges: reconnect artery pieces the segmentation broke off the seed-connected tree.

A piece is bridged if its gap to the main tree is <= MAX_GAP_MM and at least LIT_SHARE of its cells project onto DSA pixels whose peak
darkness reaches LIT_THR in both views (pieces the DSA shows dark stay disconnected). By increasing gap; a bridged piece joins the tree.
  path   least-cost path on the 0.5 mm grid through the angiogram intensity (vessels bright: cost 1 + 30 t^2, t = how far below vessel
         brightness; artery cells 0.5; vein cells impassable), accepted if length <= 2 gap + 5 mm and its mean normalized intensity
         >= 0.5 ("ct"); else a straight line ("line") unless that crosses a vein cell ("blocked").
  tube   the path, smoothed (1 mm Gaussian, ends pinned), widened into a tube whose radius tapers from the piece's caliber to the
         main-tree caliber at the joining end (90th percentile of the distance transform, capped at 1.5x the piece caliber, 0.5-2 mm).
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

from .geometry import project_points
from .sampling import nearest_lookup

MAX_GAP_MM, LIT_THR, LIT_SHARE = 10.0, 0.05, 0.5
R_PROBE_MM, R_MIN_MM, R_MAX_MM, MAIN_CAP, SMOOTH_MM = 2.5, 0.5, 2.0, 1.5, 1.0


def resample(path, ds):
    if len(path) < 2:
        return path.copy(), np.zeros(len(path))
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    m = max(int(np.ceil(s[-1] / ds)) + 1, 2)
    t = np.linspace(0, s[-1], m)
    return np.stack([np.interp(t, s, path[:, k]) for k in range(3)], 1), t


def smooth_centerline(path, step):
    pts, s = resample(path, step / 2)
    if len(pts) < 3:
        return pts, s
    sm = ndimage.gaussian_filter1d(pts, SMOOTH_MM / (step / 2), axis=0, mode="nearest")
    L = s[-1]
    w = np.clip(np.minimum(s, L - s) / max(min(SMOOTH_MM, L / 2), 1e-6), 0, 1)[:, None]
    pts = (1 - w) * pts + w * sm
    return resample(pts, step / 4)


def lit_cells(pts, cams, dsa_runs, n_frames=None):
    """(n,) bool: cell lit in both views. dsa_runs: per view dict(darkness, onset_idx); peak over frames onset..onset+n_frames-1
    (all frames after onset if n_frames is None) minus the baseline frame."""
    lit = []
    for cam, d in zip(cams, dsa_runs):
        dark, on = d["darkness"].astype(np.float32), int(d["onset_idx"])
        hi = len(dark) if n_frames is None else on + n_frames
        peak = (dark[on:hi] - dark[on - 1][None]).max(0).ravel()
        pix, _ = project_points(pts, cam)
        lit.append((pix >= 0) & (peak[np.clip(pix, 0, None)] >= LIT_THR))
    return lit[0] & lit[1]


def build(grid, idx_dom, art_mask, art_label, vein_flat, int_img, int_arr, lit_both, root):
    """grid: domain grid; idx_dom: all domain cells (flat, sorted); art_mask: which of them are artery; art_label: their class;
    vein_flat: set of flat indices (on this grid) that bridges may not cross; int_img/int_arr: angiogram (CTA/MRA) for the path cost;
    lit_both: (n_artery,) DSA-lit flags. -> (bridge flat indices (sorted, new cells only), their labels, summary)."""
    g, step = grid, grid.step

    def flat_of(pts):
        ijk = np.round((pts - g.lo) / g.step).astype(int)
        ok = ((ijk >= 0) & (ijk < np.array(g.shape))).all(1)
        out = np.full(len(pts), -1, np.int64); out[ok] = np.ravel_multi_index(tuple(ijk[ok].T), g.shape)
        return out

    aidx, aseg = idx_dom[art_mask], art_label
    ap_ = g.points_of(aidx)
    vein_set = set(vein_flat); vein_set.discard(-1)
    art_set = set(aidx.tolist())
    vol = np.zeros(g.n, bool); vol[aidx] = True
    edt = ndimage.distance_transform_edt(vol.reshape(g.shape), sampling=step).astype(np.float32).ravel()
    art_tree = cKDTree(ap_)

    def piece_radius(m):
        return float(np.clip(np.percentile(edt[aidx[m]], 90) - step / 2, R_MIN_MM, R_MAX_MM))

    def main_radius(q, r_piece):
        ii = art_tree.query_ball_point(q, R_PROBE_MM)
        r = float(np.percentile(edt[aidx[ii]], 90)) - step / 2 if len(ii) else r_piece
        return float(np.clip(r, R_MIN_MM, min(R_MAX_MM, MAIN_CAP * r_piece)))

    comp, _ = ndimage.label(vol.reshape(g.shape), np.ones((3, 3, 3), int))
    cid = comp.ravel()[aidx]
    seed = np.linalg.norm(ap_ - root, axis=1) <= 3.0
    main = np.isin(cid, list(set(cid[seed].tolist())))
    pieces = []
    for k in set(cid[~main].tolist()):
        m = cid == k
        labs, cnt = np.unique(aseg[m], return_counts=True)
        pieces.append(dict(id=int(k), m=m, n=int(m.sum()), label=int(labs[cnt.argmax()]), lit=float(lit_both[m].mean())))
    main_pts = ap_[main].copy()
    for p in pieces:
        p["gap0"] = float(cKDTree(main_pts).query(ap_[p["m"]])[0].min())
    pieces.sort(key=lambda p: p["gap0"])

    bridges, blabels = [], []
    for p in pieces:
        P = ap_[p["m"]]
        dd, ii = cKDTree(main_pts).query(P)
        gap = float(dd.min()); p["gap"] = round(gap, 2)
        if gap > MAX_GAP_MM or p["lit"] < LIT_SHARE:
            p["status"] = "far" if gap > MAX_GAP_MM else "dark"; continue
        near_main = main_pts[np.linalg.norm(main_pts - P[dd.argmin()], axis=1) <= gap + 3]
        box_lo = np.round((np.floor(np.minimum(P.min(0), near_main.min(0)) - 3) - g.lo) / step) * step + g.lo
        box_hi = np.ceil(np.maximum(P.max(0), near_main.max(0)) + 3)
        axes = [np.arange(l, h + step / 2, step) for l, h in zip(box_lo, box_hi)]
        X, Y, Z = np.meshgrid(*axes, indexing="ij"); bp = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        I = nearest_lookup(int_img, int_arr, bp).astype(np.float32)
        bf = flat_of(bp)
        is_art = np.array([f in art_set for f in bf]); is_vein = np.array([f in vein_set for f in bf])
        Iv = float(np.median(I[is_art])) if is_art.any() else float(np.percentile(I, 99))
        Ib = float(np.median(I[~is_art & ~is_vein]))
        t = np.clip((Iv - I) / max(Iv - Ib, 1e-3), 0, 1)
        cost = (1 + 30 * t ** 2).astype(np.float64)
        cost[is_art] = 0.5; cost[is_vein] = 1e6
        cost = cost.reshape(X.shape)
        to_ix = lambda q: np.round((q - box_lo) / step).astype(int)
        starts, ends = to_ix(P), to_ix(near_main)
        mcp = MCP_Geometric(cost, sampling=(step, step, step))
        cum, _ = mcp.find_costs([tuple(s) for s in starts], [tuple(e) for e in ends])
        e = ends[np.argmin(cum[tuple(ends.T)])]
        path = np.array(mcp.traceback(tuple(e))) * step + box_lo
        pf = flat_of(path)
        new = path[np.array([f not in art_set for f in pf])] if len(path) else np.zeros((0, 3))
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0
        norm_int = float(1 - np.mean(np.clip((Iv - nearest_lookup(int_img, int_arr, new)) / max(Iv - Ib, 1e-3), 0, 1))) if len(new) else 1.0
        if len(new) and length <= 2 * gap + 5 and norm_int >= 0.5 and not any(f in vein_set for f in flat_of(new)):
            p["status"], cl_raw = "ct", path
        else:
            a0, b0 = P[dd.argmin()], main_pts[ii[dd.argmin()]]
            n_s = int(np.ceil(np.linalg.norm(b0 - a0) / (0.5 * step))) + 1
            line = a0 + np.linspace(0, 1, n_s)[:, None] * (b0 - a0)
            lf = np.unique(flat_of(line)); lf = lf[lf >= 0]
            new_f = np.array([f for f in lf if f not in art_set], np.int64)
            if any(int(f) in vein_set for f in new_f):
                p["status"] = "blocked"; continue
            new = g.points_of(new_f) if len(new_f) else np.zeros((0, 3))
            p["status"], cl_raw = "line", line
        cl, s = smooth_centerline(cl_raw, step)
        rp = piece_radius(p["m"])
        if cKDTree(P).query(cl[0])[0] > cKDTree(P).query(cl[-1])[0]:
            cl, s = cl[::-1].copy(), s[-1] - s[::-1]
        r0, r1 = rp, main_radius(cl[-1], rp)
        L = max(s[-1], 1e-6)
        rr = r0 + (r1 - r0) * s / L
        tlo = np.round((cl.min(0) - R_MAX_MM - step - g.lo) / step) * step + g.lo
        thi = cl.max(0) + R_MAX_MM + step
        tax = [np.arange(l, h + step / 2, step) for l, h in zip(tlo, thi)]
        TX, TY, TZ = np.meshgrid(*tax, indexing="ij"); tp = np.stack([TX.ravel(), TY.ravel(), TZ.ravel()], 1)
        d, j = cKDTree(cl).query(tp)
        tp = tp[d <= rr[j] + step / 2]
        tf = flat_of(tp)
        ok = (tf >= 0) & np.array([f not in art_set and f not in vein_set for f in tf], bool)
        tube_f = np.unique(np.concatenate([tf[ok], flat_of(new)]))
        tube_f = tube_f[tube_f >= 0]
        tube = g.points_of(tube_f) if len(tube_f) else np.zeros((0, 3))
        p.update(r_end0_mm=round(r0, 2), r_end1_mm=round(r1, 2), tube_n=int(len(tube_f)), length_mm=round(float(L), 1))
        for f in tube_f:
            art_set.add(int(f))
        if len(tube):
            bridges.append(tube); blabels.append(np.full(len(tube), p["label"]))
        main_pts = np.concatenate([main_pts, P] + ([tube] if len(tube) else []))
    bpts = np.concatenate(bridges) if bridges else np.zeros((0, 3))
    blab = np.concatenate(blabels) if blabels else np.zeros(0, int)
    bi, first = np.unique(flat_of(bpts), return_index=True) if len(bpts) else (np.zeros(0, np.int64), np.zeros(0, int))
    assert (bi >= 0).all() and not np.isin(bi, idx_dom).any()
    st = [p["status"] for p in pieces]
    summary = dict(n_artery=int(len(aidx)), main_share_before=round(float(main.mean()), 4), n_pieces=len(pieces), n_bridge_cells=int(len(bi)),
                   by_status={s_: st.count(s_) for s_ in sorted(set(st))})
    return bi, (blab[first].astype(np.int16) if len(bpts) else np.zeros(0, np.int16)), summary


def merge(z, bi, sdist_new):
    """Domain dict + bridge cells -> new domain dict (domain_idx sorted, sdist extended)."""
    idx = np.concatenate([z["domain_idx"].astype(np.int64), bi])
    order = np.argsort(idx, kind="stable")
    out = dict(z)
    out["domain_idx"] = idx[order].astype(z["domain_idx"].dtype)
    out["sdist"] = np.concatenate([z["sdist"], np.asarray(sdist_new, np.float16)])[order]
    return out
