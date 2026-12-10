"""512 x 512 NCA-ready DSA runs for one ISLES'24 patient (format: nca_vessel/dsa.py).

Inputs per run (a = pre lateral, b = pre PA, c = post lateral, d = post PA):
  --dsa_dir   <pid>_<run>_0000.nii.gz   raw DSA frames (H, W, T), 12-bit intensities
  --seg_dir   <pid>_<run>.nii.gz        per-frame DSA vessel labels (1 = vessel, 2 = injected ICA)
Processing:
  onset      min(first frame with label 2, first frame whose median trunk intensity dips > 400 below its own bright level)
  baseline   median of the pre-contrast frames (90th percentile over time if contrast is already in frame 0)
  darkness   (baseline - frame) / 2000 clipped to [0, 1]; burned-in text (very dark / bright pixels) zeroed
  masks      artery = label 1|2 over contrast frames, icamask = label 2; area-pooled to 512 px and thresholded at 0.18
  arrival    nca_vessel.dsa.arrival_time on artery pixels, mask-normalized pooling
  orientation  frames are rotated (rot90 k=1, then vertical flip) into the detector orientation of the camera model
Then, as used for every result in the paper:
  onset 0    no baseline frame: the trunk onset is used if > 0, else an all-zero frame is prepended (onset 1)
  real time  with --onsets / --frame_times (JSON {pid: raw onset}, {pid: {run: [times_s]}}): runs a and b get one shared onset and
             their DICOM frame times (frames are not always evenly spaced: 0.5 s, later 1 s or 2 s)
  --no_onset_fix  skip both steps (raw detected onset, no prepended frame): the runs the paper used for the bridges' DSA-lit test
Writes <out>/<pid>/<run>.npz and qc.json.  Usage: build_dsa_dataset.py <pid> --dsa_dir ... --seg_dir ... --out ... [--onsets f --frame_times f] [--no_onset_fix]
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nca_vessel.dsa import arrival_time, fix_zero_onset, pool, set_onset_and_times      # noqa: E402

DARK_SCALE, MASK_THR, S = 2000.0, 0.18, 512
RUNS = ("a", "b", "c", "d")


def correct(a):
    return np.rot90(a, k=1)[::-1, :]


def trunk_onset(frames, trunk):
    m = np.array([np.median(frames[:, :, t][trunk]) for t in range(frames.shape[2])])
    hit = np.nonzero(np.percentile(m, 90) - m > 400)[0]
    return int(hit[0]) if len(hit) else None


def prepare_run(dsa_path, seg_path):
    frames = np.asarray(nib.load(dsa_path).dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(seg_path).dataobj)
    assert seg.shape == frames.shape, f"frames {frames.shape} vs labels {seg.shape}"
    H, W, T = frames.shape
    assert T >= 6, f"only {T} frames"
    l2 = seg == 2
    n2 = l2.sum(axis=(0, 1))
    assert (n2 > 0).any(), "no injected-ICA pixels in any frame"
    onset_label2 = int(np.argmax(n2 > 0))
    onset_trunk = trunk_onset(frames, l2.any(axis=2))
    onset = onset_label2 if onset_trunk is None else min(onset_trunk, onset_label2)
    precontrast = onset >= 1
    text = binary_dilation((frames.min(axis=2) < 300) | (frames.max(axis=2) > 3300), iterations=3)
    f0 = onset if precontrast else 0
    union = np.isin(seg[:, :, f0:], [1, 2]).any(axis=2) & ~text
    label2 = l2[:, :, f0:].any(axis=2) & ~text
    if precontrast:
        base, onset_eff = np.median(frames[:, :, :onset], axis=2), onset
    else:
        base, onset_eff = np.percentile(frames, 90, axis=2), 1
    ys, xs = np.nonzero(union)
    arr, _, _ = arrival_time(frames[ys, xs, :], onset_eff, base=base[ys, xs])
    amap = np.full((H, W), np.nan, np.float32)
    amap[ys, xs] = arr
    valid = np.isfinite(amap)
    dark = np.stack([pool(correct(np.where(text, 0.0, np.clip((base - frames[:, :, t]) / DARK_SCALE, 0, 1))), S) for t in range(T)]).astype(np.float16)
    pv = pool(correct(valid.astype(np.float32)), S)
    pa = pool(correct(np.where(valid, amap, 0.0)), S)
    arrival = np.where(pv > 1e-3, pa / np.maximum(pv, 1e-3), np.nan).astype(np.float32)
    artery = pool(correct(union.astype(np.float32)), S) > MASK_THR
    ica = pool(correct(label2.astype(np.float32)), S) > MASK_THR
    arrival[~artery] = np.nan
    qc = dict(native_h=int(H), n_frames=int(T), onset_used=int(onset), onset_trunk=onset_trunk, onset_label2=onset_label2, precontrast=bool(precontrast))
    return dict(darkness=dark, arrival=arrival, artery=artery, icamask=ica, onset_idx=onset, n_frames=T, native_h=H, precontrast=precontrast), qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    ap.add_argument("--dsa_dir", required=True); ap.add_argument("--seg_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--onsets", default=None); ap.add_argument("--frame_times", default=None)
    ap.add_argument("--no_onset_fix", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) / a.pid
    out.mkdir(parents=True, exist_ok=True)
    onsets = json.loads(Path(a.onsets).read_text()) if a.onsets else {}
    ftimes = json.loads(Path(a.frame_times).read_text()) if a.frame_times else {}
    qcs = []
    for run in RUNS:
        fd, fs = Path(a.dsa_dir) / f"{a.pid}_{run}_0000.nii.gz", Path(a.seg_dir) / f"{a.pid}_{run}.nii.gz"
        if not (fd.exists() and fs.exists()):
            qcs.append(dict(run=run, error="missing input")); continue
        z, qc = prepare_run(fd, fs)
        if a.no_onset_fix:
            pass
        elif a.pid in onsets and run in ("a", "b"):
            z = set_onset_and_times(z, int(onsets[a.pid]), ftimes[a.pid][run])
            qc["real_time"] = dict(onset_raw=int(onsets[a.pid]))
        else:
            z = fix_zero_onset(z, qc["onset_trunk"])
        qc.update(run=run, onset_idx_final=int(z["onset_idx"]), n_frames_final=int(z["n_frames"]))
        np.savez_compressed(out / f"{run}.npz", **z)
        qcs.append(qc)
    (out / "qc.json").write_text(json.dumps(qcs, indent=1))
    print(a.pid, json.dumps(qcs), flush=True)


if __name__ == "__main__":
    main()
