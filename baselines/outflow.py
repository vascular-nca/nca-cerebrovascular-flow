"""Inflow and washout for the geometry-only priors, driven by the measured carotid DSA curve.

Flood fill: a voxel is filled from its arrival s for D seconds, D = half-max width of the carotid DSA curve (bolus_width).
Transit / network physics: laminar advection of the carotid inlet curve. Fluid at radius r moves at 2U(1 - r^2/R^2), so the flux-weighted
transit-time density to a voxel with mean transit time tau is h(u) = tau^2 / (2 u^3) for u >= tau/2 (front on the centerline at tau/2).
  inlet           carotid DSA curve at the seed voxels' pixels (3x3-mean darkness, baseline subtracted), peak-normalized, shifted so
                  its half-max rise is at t = 0, mean of the two views; after the last frame it decays with its own last slope (>= 0)
  concentration   c(t) = integral c_in(t - u) h(u) du, on a table of tau values (union of 400 even steps and 400 quantiles of the voxel
                  taus), linearly interpolated per voxel
  filled          while c >= half of that voxel's own peak (peak over an extended window); fronts after that window are never filled
"""
import numpy as np

DT = 1 / 128                     # s, time step of the convolution


def fwhm(c, t):
    """Half-max width of one curve: first up-crossing to last down-crossing, linear; truncated = still above half max at the end.
    -> (width_s, rise_s, truncated)."""
    pk = c.max()
    above = np.flatnonzero(c >= 0.5 * pk)
    i, j = above[0], above[-1]
    t0 = t[i] if i == 0 else t[i - 1] + (0.5 * pk - c[i - 1]) / max(c[i] - c[i - 1], 1e-12) * (t[i] - t[i - 1])
    trunc = j == len(c) - 1
    t1 = t[j] if trunc else t[j] + (c[j] - 0.5 * pk) / max(c[j] - c[j + 1], 1e-12) * (t[j + 1] - t[j])
    return float(t1 - t0), float(t0), bool(trunc)


def bolus_width(seed_curves):
    """seed_curves: list of (curve, t) per view (mean darkness at the seed pixels). -> D (s), per-view info.
    Per-view widths are rounded to 1 ms and D to 0.1 ms, as in the paper's runs."""
    info = []
    for cv, t in seed_curves:
        w, t0, tr = fwhm(cv, t)
        info.append(dict(width_s=round(w, 3), half_max_rise_s=round(t0, 3), truncated=tr))
    return round(float(np.mean([r["width_s"] for r in info])), 4), info


def inlet(seed_curves):
    """-> fine time grid g (s), inlet c_in(g) (peak 1, half-max rise at 0, mean of the views), per-view info."""
    g = np.arange(-4.0, 30.0, DT)
    acc, info = [], []
    for cv, t in seed_curves:
        cv = cv / cv.max()
        w, t0, tr = fwhm(cv, t)
        tt = t - t0
        f = np.interp(g, tt, cv, left=0.0, right=np.nan)
        last = np.flatnonzero(np.isfinite(f))[-1]
        slope = min(0.0, (cv[-1] - cv[-2]) / max(tt[-1] - tt[-2], 1e-9))
        f[last + 1:] = np.clip(cv[-1] + slope * (g[last + 1:] - tt[-1]), 0, None)
        acc.append(f)
        info.append(dict(fwhm_s=round(w, 3), truncated=tr, last_t_s=round(float(tt[-1]), 3)))
    return g, np.mean(acc, 0), info


def conc_table(g, cin, taus, tq_ext):
    """c(t) at times tq_ext for each tau: integral cin(t - u) h_tau(u) du, h = tau^2 / (2 u^3), u >= tau / 2."""
    out = np.zeros((len(taus), len(tq_ext)))
    for k, tau in enumerate(taus):
        if tau <= 1e-9:
            out[k] = np.interp(tq_ext, g, cin)
            continue
        u = np.arange(tau / 2, tq_ext[-1] - g[0], DT)
        if len(u) == 0:
            continue
        F = 1 - tau ** 2 / (4 * np.r_[u, u[-1] + DT] ** 2)                # CDF of h
        p = np.diff(F)
        um = u + DT / 2
        out[k] = (np.interp(tq_ext[:, None] - um[None, :], g, cin, left=0.0, right=0.0) * p[None, :]).sum(1)
    return out


def tau_grid(tau_ok, n=400):
    hi = float(tau_ok.max()) if len(tau_ok) else 0.0
    g = np.r_[0.0, np.linspace(0, hi, n), np.quantile(tau_ok, np.linspace(0, 1, n))] if len(tau_ok) else np.array([0.0, 1.0])
    g = np.unique(g)
    return g if len(g) >= 2 else np.array([0.0, max(hi, 1e-6)])


def physics_on(s, g, cin, tq, tmax_ext):
    """s: front arrival per voxel (s after the inlet's half-max rise, NaN = unreached); tq: query times. -> filled (T, n) bool."""
    tau = np.where(np.isfinite(s), 2 * s, np.nan)
    tq_ext = np.r_[tq, np.arange(tq[-1] + DT * 8, tmax_ext, DT * 8)]
    use = np.isfinite(tau) & (tau / 2 < tq_ext[-1])
    taus = tau_grid(tau[use])
    T = conc_table(g, cin, taus, tq_ext)
    t = tau[use]
    idx = np.clip(np.searchsorted(taus, t), 1, len(taus) - 1)
    w = ((t - taus[idx - 1]) / (taus[idx] - taus[idx - 1]))[:, None]
    c = (1 - w) * T[idx - 1] + w * T[idx]
    pk = c.max(1)
    on_u = (c[:, :len(tq)] >= 0.5 * pk[:, None]) & (pk > 1e-6)[:, None]
    on = np.zeros((len(tq), len(s)), bool)
    on[:, use] = on_u.T
    return on
