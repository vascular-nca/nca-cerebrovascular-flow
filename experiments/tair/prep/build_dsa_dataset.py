"""512 x 512 DSA arrays of one TAIR biplane pair, in the dataset format of nca_vessel/dsa.py (run a = lateral, b = frontal).

Per view:
  frames     the run's video frames (poses.json "video"), grayscale, cropped to the DSA crop, text pixels (skull mask) filled with the
             median; only the de-duplicated DSA frames are kept (segmentation_runs.csv unique_frame_video_index).
  ICA trunk  DSA label 2 on the arterial MIP (_art.png), largest connected component; fallback: label 2 in >= 2 arterial-phase frames.
  onset      min(first frame t with >= 100 label-2 pixels in both t and t+1, first frame whose median trunk intensity is darker than its
             90th percentile over time by > 20 % of the trunk's range).
  baseline   median of the frames before onset; with contrast already in the first frame: the 90th percentile over time, and an
             all-zero baseline frame is prepended (onset 1).
  darkness   (baseline - frame) / DARK_SCALE clipped to [0, 1]. DARK_SCALE is one fixed value for all TAIR runs, chosen so the median
             peak artery darkening of the TAIR views equals that of the ISLES'24 DSA used in the paper.
  artery     DSA label 1 | 2 on the arterial MIP; icamask = the ICA trunk; bilinear to the detector, threshold 0.18.
  arrival    nca_vessel.dsa.arrival_time on artery pixels (intensities rescaled to the ISLES units its thresholds assume).
Writes <out>/<pid>/{a,b}.npz.
Optional --corrections: biplane pairing fixes found by inspection ({"patients": {pid: {run: {"drop": [frames], "onset_shift": n}}}}),
applied to the saved arrays (00074: frontal onset +1; 00141: frame 8, a duplicate, dropped in both views).
Usage: build_dsa_dataset.py <pid> --tair d --reg d --out d [--corrections f]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nca_vessel.dsa import arrival_time                           # noqa: E402
from common import RUN_OF_VIEW, VIEWS, crop_to_detector, pair     # noqa: E402

DARK_SCALE = 136.98725702402172      # gray levels per darkness unit (fixed for all TAIR runs)
ISLES_RAW_SCALE = 2000.0             # ISLES darkness = (base - raw) / 2000
MIN_L2_PX, TRUNK_FRAC, MASK_THR = 100, 0.2, 0.18


def lcc(m):
    lab, n = ndimage.label(m, np.ones((3, 3), int))
    return m if n == 0 else lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)


def read_run(tair, reg, pid, view, segruns):
    _, p = pair(reg, pid)
    v = p["views"][view]
    tag, crop = v["dsa_tag"], v["dsa_crop"]
    r = segruns.loc[tag]
    r0, r1, c0, c1 = crop["r0"], crop["r1"], crop["c0"], crop["c1"]
    start, end = int(v["video"]["start_frame"]), int(v["video"]["end_frame"])
    vf = Path(v["video"]["file"])                     # stored relative to the folder holding tair-project-data/
    cap = cv2.VideoCapture(str(Path(tair) / (vf.relative_to(vf.parts[0]) if vf.parts[0] == "tair-project-data" else vf)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    fr = []
    for _ in range(end - start + 1):
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[r0:r1, c0:c1])
    cap.release()
    assert len(fr) == int(r.n_video), f"{tag}: read {len(fr)} video frames, expected {r.n_video}"
    uidx = [int(x) for x in str(r.unique_frame_video_index).split()]
    U = np.stack([fr[i] for i in uidx]).astype(np.float32)
    h, w = U.shape[1:]
    valid = cv2.imread(str(Path(reg) / "dsa" / "skull" / f"{tag}_SKULL_mask.png"), 0) > 0
    U[:, ~valid] = np.median(U[:, valid])
    art = np.rint(cv2.imread(str(Path(reg) / "dsa" / "segmentation" / f"{tag}_art.png"), 0) / 100.0).astype(np.int16)
    fl = np.asanyarray(nib.load(Path(reg) / "dsa" / "segmentation" / f"{tag}_frame.nii.gz").dataobj)
    if fl.shape == (w, h, len(uidx)) and (w, h) != (h, w):
        fl = fl.transpose(1, 0, 2)
    assert fl.shape == (h, w, len(uidx)), f"{tag}: frame labels {fl.shape} vs crop {(h, w, len(uidx))}"
    a0, a1 = int(r.art0), int(r.art1)
    art_u = [i for i, x in enumerate(uidx) if a0 <= x <= a1]
    return dict(tag=tag, crop=crop, uidx=uidx, U=U, valid=valid, art=art, frame_lab=fl, art_u=art_u)


def onset_and_base(R):
    U, valid, art, fl = R["U"], R["valid"], R["art"], R["frame_lab"]
    ica = lcc((art == 2) & valid)
    if not ica.any():
        cnt = sum(((fl[:, :, t] == 2) & valid).astype(int) for t in R["art_u"]) if R["art_u"] else np.zeros_like(valid, int)
        ica = lcc(cnt >= 2)
    n2 = np.array([int(((fl[:, :, t] == 2) & valid).sum()) for t in range(U.shape[0])])
    both = (n2[:-1] >= MIN_L2_PX) & (n2[1:] >= MIN_L2_PX)
    cands = [int(np.argmax(both))] if both.any() else []
    if ica.any():
        m = np.array([np.median(U[t][ica]) for t in range(U.shape[0])])
        rng = np.percentile(m, 90) - m.min()
        hit = np.nonzero(np.percentile(m, 90) - m > TRUNK_FRAC * rng)[0]
        if len(hit) and rng > 0:
            cands.append(int(hit[0]))
    assert cands, f"{R['tag']}: no onset"
    onset = min(cands)
    pre = onset >= 1
    base = np.median(U[:onset], axis=0) if pre else np.percentile(U, 90, axis=0)
    return dict(ica=ica, onset=onset, precontrast=bool(pre), base=base)


def build(tair, reg, pid, out, corrections=None):
    segruns = pd.read_csv(Path(reg) / "dsa" / "segmentation_runs.csv", dtype={"pid": str}).set_index("tag")
    (Path(out) / pid).mkdir(parents=True, exist_ok=True)
    for view in VIEWS:
        R = read_run(tair, reg, pid, view, segruns)
        R.update(onset_and_base(R))
        crop = R["crop"]
        D = np.clip(R["base"][None] - R["U"], 0, None) * R["valid"][None]
        on, uidx, art_u = R["onset"], R["uidx"], R["art_u"]
        if not R["precontrast"]:
            D = np.concatenate([np.zeros_like(D[:1]), D])
            uidx, art_u, on = [-1] + uidx, [i + 1 for i in art_u], 1
        T = D.shape[0]
        artery_c = np.isin(R["art"], [1, 2]) & R["valid"]
        artery = crop_to_detector(artery_c.astype(np.float32), crop) > MASK_THR
        ica = crop_to_detector(R["ica"].astype(np.float32), crop) > MASK_THR
        dark = np.stack([crop_to_detector(np.clip(D[t] / DARK_SCALE, 0, 1), crop) for t in range(T)]).astype(np.float16)
        k = ISLES_RAW_SCALE / DARK_SCALE
        ys, xs = np.nonzero(artery_c)
        Ueq, base_eq = R["U"] * k, R["base"] * k
        if not R["precontrast"]:
            Ueq = np.concatenate([base_eq[None], Ueq])
        arr, _, _ = arrival_time(Ueq[:, ys, xs].T, on, base=base_eq[ys, xs])
        amap = np.full(artery_c.shape, np.nan, np.float32)
        amap[ys, xs] = arr
        okm = np.isfinite(amap)
        pv = crop_to_detector(okm.astype(np.float32), crop)
        pa = crop_to_detector(np.where(okm, amap, 0.0), crop)
        arrival = np.where(pv > 1e-3, pa / np.maximum(pv, 1e-3), np.nan).astype(np.float32)
        arrival[~artery] = np.nan
        valid = crop_to_detector(R["valid"].astype(np.float32), crop) > 0.5
        uidx = np.array(uidx)
        rng = np.array([min(art_u), max(art_u)] if art_u else [-1, -1])
        c = (corrections or {}).get(RUN_OF_VIEW[view], {})
        drop = sorted(c.get("drop", []))
        if drop:                                              # duplicated DSA frames: removed, indices shift down
            keep = np.setdiff1d(np.arange(T), drop)
            dark, uidx, T = dark[keep], uidx[keep], len(keep)
            on -= sum(k < on for k in drop)
            if art_u:
                rng = np.array([rng[0] - sum(k < rng[0] for k in drop), rng[1] - sum(k <= rng[1] for k in drop)])
        on += int(c.get("onset_shift", 0))                    # biplane pairing: this view's frame j pairs with the other's j - shift
        np.savez_compressed(Path(out) / pid / f"{RUN_OF_VIEW[view]}.npz", darkness=dark, arrival=arrival, artery=artery, icamask=ica,
                            onset_idx=on, n_frames=T, native_h=int(R["U"].shape[1]), precontrast=R["precontrast"], valid=valid,
                            video_frame_index=uidx, art_range_frames=rng, dark_scale=DARK_SCALE, tag=R["tag"], view=view)
        print(f"{R['tag']} ({view}): {T} frames, onset {on}, artery px {int(artery.sum())}" + (f", corrected {c}" if c else ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    ap.add_argument("--tair", required=True)
    ap.add_argument("--reg", required=True)
    ap.add_argument("--corrections", default=None, help="pairing_corrections.json: per patient and run, frames to drop / onset shift")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    corr = json.loads(Path(a.corrections).read_text())["patients"].get(a.pid) if a.corrections else None
    build(a.tair, a.reg, a.pid, a.out, corr)
