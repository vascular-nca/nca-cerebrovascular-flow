"""DSA helpers shared by the dataset builders: per-pixel arrival time, area pooling onto the detector grid, onset handling.

Dataset format (one npz per DSA run, on the 512 x 512 detector grid of the camera model):
  darkness  (T, 512, 512) float16   baseline-subtracted contrast, (baseline - intensity) / scale, clipped to [0, 1]
  artery    (512, 512) bool         DSA artery mask (union over contrast frames)
  icamask   (512, 512) bool         injected ICA trunk
  arrival   (512, 512) float32      half-maximum arrival (frames after the last pre-contrast frame), NaN off-artery
  onset_idx                          first frame with contrast (>= 1; frame onset_idx - 1 is the baseline)
  n_frames, native_h, precontrast
  times_s   optional (T,)            acquisition time of each frame (s); without it frames are taken as 0.5 s apart
  art_range_frames  optional         first and last frame of the arterial phase (for arterial-only runs)
"""
import numpy as np

MIN_AMP = 300.0          # raw intensity units (ISLES DSA, 12 bit)
RECOVER_FRAC = 0.25


def arrival_time(curves, onset, min_amp=MIN_AMP, recover_frac=RECOVER_FRAC, base=None):
    """curves (N, T) raw intensity (contrast = darker). First pass = frames from onset until the curve has recovered by recover_frac of
    its running peak; arrival = fractional frame where darkness first reaches half of the first-pass peak, in frames after the last
    pre-contrast frame. -> (arrival, peak value, peak frame); arrival NaN where the peak is below min_amp."""
    N, T = curves.shape
    if base is None:
        base = np.median(curves[:, :onset], axis=1)
    D = base[:, None] - curves
    peak_val = np.full(N, -np.inf)
    peak_t = np.full(N, onset)
    active = np.ones(N, bool)
    for t in range(onset, T):
        better = active & (D[:, t] > peak_val)
        peak_val[better] = D[better, t]
        peak_t[better] = t
        recovered = active & (peak_val > 0) & (D[:, t] < peak_val * (1 - recover_frac))
        active &= ~recovered
    valid = peak_val >= min_amp
    half = 0.5 * peak_val
    t_half = np.full(N, np.nan)
    for t in range(onset, T):
        cond = valid & np.isnan(t_half) & (D[:, t] >= half) & (t <= peak_t)
        if cond.any():
            prev, cur = D[cond, t - 1], D[cond, t]
            frac = np.clip((half[cond] - prev) / np.maximum(cur - prev, 1e-6), 0, 1)
            t_half[cond] = (t - 1) + frac
    return t_half - (onset - 1), peak_val, peak_t


def pool(a, size=512):
    """Area pooling (adaptive average) of a 2D array to size x size."""
    import torch
    import torch.nn.functional as F
    return F.adaptive_avg_pool2d(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None], size)[0, 0].numpy()


def fix_zero_onset(z, onset_trunk=None):
    """A run whose detected onset is frame 0 has no baseline frame. If a later trunk onset exists use it; otherwise prepend an all-zero
    frame (the DSA is mask-subtracted) and set onset 1. z: dict of the run's arrays (modified copy returned)."""
    if int(z["onset_idx"]) != 0:
        return z
    z = dict(z)
    if onset_trunk and int(onset_trunk) > 0:
        z["onset_idx"] = np.array(int(onset_trunk), dtype=np.asarray(z["onset_idx"]).dtype)
    else:
        z["darkness"] = np.concatenate([np.zeros_like(z["darkness"][:1]), z["darkness"]])
        z["onset_idx"] = np.array(1, dtype=np.asarray(z["onset_idx"]).dtype)
        z["n_frames"] = np.array(int(z["n_frames"]) + 1, dtype=np.asarray(z["n_frames"]).dtype)
    return z


def set_onset_and_times(z, onset_raw, times_s, half_s=0.5):
    """Real-time version of a run: one onset shared by both views (raw frame index of the first contrast frame) and the true frame
    times. Onset 0 -> an all-zero frame is prepended, half_s before raw frame 0."""
    z = dict(z)
    nf = int(z["n_frames"])
    t = np.asarray(times_s, float)
    assert z["darkness"].shape[0] == nf == len(t), f"darkness {z['darkness'].shape[0]}, n_frames {nf}, times {len(t)}"
    if onset_raw == 0:
        z["darkness"] = np.concatenate([np.zeros_like(z["darkness"][:1]), z["darkness"]])
        t = np.r_[t[0] - half_s, t]
        z["n_frames"] = np.array(nf + 1, dtype=np.asarray(z["n_frames"]).dtype)
        z["onset_idx"] = np.array(1, dtype=np.asarray(z["onset_idx"]).dtype)
    else:
        z["onset_idx"] = np.array(onset_raw, dtype=np.asarray(z["onset_idx"]).dtype)
    z["times_s"] = t
    return z
