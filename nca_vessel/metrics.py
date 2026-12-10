"""Agreement between rendered NCA projections and the DSA (the paper's metrics).

Inputs per view: tgt, pred (J+1, H, W) contrast frames 0..J (frame 0 = last pre-contrast frame, zero in both), frame times (J+1,) in s,
and boolean pixel sets (regions). Frames 1..J are scored.
  Dice      masks = contrast >= tau. per_frame: Dice per frame (frames with both masks empty skipped), mean over frames;
            tmax: Dice of the time-maximum masks.
  image     per frame, then mean over frames: ncc (Pearson r of intensities), ssim (data_range 1, map averaged over the region),
            cldice (centerline Dice of the tau 0.05 masks), dice0 (plain Dice), tol1 / tol2 (Dice with a 1 / 2 px tolerance)
  timing    dnc: Pearson r of the frame-to-frame change images, mean over frame pairs (dnc_pool: pooled);
            sign: among pixels whose DSA contrast changes by >= 0.02, share where the model changes the same way by >= 0.02;
            pixcorr: median per-pixel Pearson r of the contrast curves over pixels both reach >= 0.05 (model_filled: share of such DSA
            pixels the model also fills); lag_abs_s / lag_signed_s: per-pixel shift (0.05 s grid on the real frame times, within
            +-3 s) maximizing the curve correlation, median |lag| and median lag (+ = model later)
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.metrics import structural_similarity
from skimage.morphology import skeletonize

TAUS = (0.05, 0.10, 0.20)
TAU = 0.05
MIN_PEAK, EPS, DT, MAXLAG = 0.05, 0.02, 0.05, 3.0


def dice(a, b):
    s = a.sum() + b.sum()
    return None if s == 0 else float(2 * (a & b).sum() / s)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return None if d == 0 else float((a * b).sum() / d)


def tol_dice(p, t, d):
    if p.sum() + t.sum() == 0:
        return None
    if d == 0:
        return float(2 * (p & t).sum() / (p.sum() + t.sum()))
    dt_t = distance_transform_edt(~t) if t.any() else np.full(t.shape, np.inf)
    dt_p = distance_transform_edt(~p) if p.any() else np.full(p.shape, np.inf)
    return float(((dt_t[p] <= d).sum() + (dt_p[t] <= d).sum()) / (p.sum() + t.sum()))


def cldice(p, t):
    if not p.any() or not t.any():
        return None
    sp, st = skeletonize(p), skeletonize(t)
    tprec = (sp & t).sum() / max(sp.sum(), 1)
    tsens = (st & p).sum() / max(st.sum(), 1)
    return None if tprec + tsens == 0 else float(2 * tprec * tsens / (tprec + tsens))


def frame_metrics(pf, tf, m):
    out = dict(ncc=ncc(pf[m], tf[m]))
    _, smap = structural_similarity(tf, pf, data_range=1.0, full=True)
    out["ssim"] = float(smap[m].mean())
    P, T = (pf >= TAU) & m, (tf >= TAU) & m
    out["cldice"] = cldice(P, T)
    for d in (0, 1, 2):
        out[f"tol{d}" if d else "dice0"] = tol_dice(P, T, d)
    return out


def _mean(x):
    x = [v for v in x if v is not None]
    return round(float(np.mean(x)), 4) if x else None


def dice_scores(tgt, pred, regions):
    """regions: name -> mask. Keys per_frame_<region>_<tau>, tmax_<region>_<tau>."""
    t, p = tgt[1:], pred[1:]
    out = {}
    for tau in TAUS:
        for reg, m in regions.items():
            out[f"per_frame_{reg}_{tau:g}"] = _mean([dice((t[j] >= tau) & m, (p[j] >= tau) & m) for j in range(len(t))])
            out[f"tmax_{reg}_{tau:g}"] = dice((t.max(0) >= tau) & m, (p.max(0) >= tau) & m)
    return out


def image_scores(tgt, pred, regions):
    """Keys model_<region>_<metric>."""
    t, p = tgt[1:].astype(np.float32), pred[1:].astype(np.float32)
    out = {}
    for reg, m in regions.items():
        per = [frame_metrics(p[j], t[j], m) for j in range(len(t))]
        for k in per[0]:
            out[f"model_{reg}_{k}"] = _mean([f[k] for f in per])
    return out


def lags(pm, td, tt):
    """pm, td (J, N) curves at frames 1..J; tt (J+1,) times incl. frame 0 -> per-pixel best shift (s), positive = model later."""
    g = np.arange(0, tt[-1] + 1e-9, DT)
    full_p = np.vstack([np.zeros((1, pm.shape[1])), pm])
    full_d = np.vstack([np.zeros((1, td.shape[1])), td])
    P = np.stack([np.interp(g, tt, full_p[:, i]) for i in range(pm.shape[1])], 1)
    D = np.stack([np.interp(g, tt, full_d[:, i]) for i in range(td.shape[1])], 1)
    best, out = np.full(P.shape[1], -np.inf), np.zeros(P.shape[1])
    for k in range(-int(MAXLAG / DT), int(MAXLAG / DT) + 1):
        a, b = (P[k:], D[:len(D) - k]) if k >= 0 else (P[:len(P) + k], D[-k:])
        if len(a) < 4 or len(a) != len(b):       # shifts longer than a short window (TAIR: 1-2 s < 3 s) give mismatched slices
            continue
        a0, b0 = a - a.mean(0), b - b.mean(0)
        c = (a0 * b0).sum(0) / np.maximum(np.sqrt((a0 ** 2).sum(0) * (b0 ** 2).sum(0)), 1e-12)
        upd = c > best
        best[upd], out[upd] = c[upd], k * DT
    return out


def timing_scores(tgt, pred, regions, times):
    """-> region -> dict(n_px, dnc, dnc_pool, sign, model_filled, pixcorr, lag_abs_s, lag_signed_s)."""
    J = len(tgt) - 1
    res = {}
    for name, m in regions.items():
        flat = np.flatnonzero(m.ravel())
        T_, P_ = tgt.reshape(J + 1, -1)[:, flat].astype(np.float32), pred.reshape(J + 1, -1)[:, flat].astype(np.float32)
        dT, dP = np.diff(T_, axis=0), np.diff(P_, axis=0)
        per = [x for x in (ncc(dP[j], dT[j]) for j in range(J)) if x is not None]
        e = dict(n_px=int(len(flat)), dnc=round(float(np.mean(per)), 4) if per else None, dnc_pool=ncc(dP.ravel(), dT.ravel()))
        ag = []
        for j in range(J):
            ch = np.abs(dT[j]) >= EPS
            if ch.sum() >= 30:
                ag.append(float(((np.sign(dT[j][ch]) == np.sign(dP[j][ch])) & (np.abs(dP[j][ch]) >= EPS)).mean()))
        e["sign"] = round(float(np.mean(ag)), 4) if ag else None
        dpk, mpk = T_[1:].max(0), P_[1:].max(0)
        okd = dpk >= MIN_PEAK
        ok = okd & (mpk >= MIN_PEAK) & (T_[1:].std(0) > 0) & (P_[1:].std(0) > 0)
        e["model_filled"] = round(float(ok.sum() / max(okd.sum(), 1)), 4)
        if ok.sum() >= 30:
            a0 = P_[1:, ok] - P_[1:, ok].mean(0)
            b0 = T_[1:, ok] - T_[1:, ok].mean(0)
            r = (a0 * b0).sum(0) / np.sqrt((a0 ** 2).sum(0) * (b0 ** 2).sum(0))
            e["pixcorr"] = round(float(np.median(r)), 4)
            sel = np.flatnonzero(ok)
            if len(sel) > 20000:
                sel = np.random.default_rng(0).choice(sel, 20000, replace=False)
            lg = lags(P_[1:, sel], T_[1:, sel], np.asarray(times, float))
            e["lag_abs_s"] = round(float(np.median(np.abs(lg))), 3)
            e["lag_signed_s"] = round(float(np.median(lg)), 3)
        res[name] = e
    return res


def summary(values):
    """median, q1, q3 of the non-missing values."""
    x = np.array([v for v in values if v is not None], float)
    return dict(n=int(len(x)), median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)))


def paper_round(s, key):
    """The paper's tables: image-metric summaries rounded to 3 decimals before printing 2 (as the original table scripts did);
    the per-pixel curve correlation (key 'pixcorr') is printed from the unrounded summary."""
    return s if key == "pixcorr" else {k: (round(v, 3) if k != "n" else v) for k, v in s.items()}
