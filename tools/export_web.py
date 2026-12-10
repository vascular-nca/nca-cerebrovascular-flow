"""Export one rollout for the project page (docs/): voxel positions, compartment labels and per-frame contrast, packed as bytes in
lossless PNGs (3 bytes per pixel, alpha 255; the page decodes them without color management).

  points.png   int16 voxel indices (i, j, k) on the 0.5 mm grid, reached voxels first (contrast > 0.05 at some time), then the rest
  label.png    uint8 per reached voxel: 1 artery, 2 vein
  atten.png    uint8 (T, n_reached), frame-major: contrast / scale of its compartment (scale = 95th percentile of contrast > 0.02)
  meta.json    grid origin + step, counts, frame times, per-compartment scale, view axes (lateral and PA camera directions)
Optional --frames <score frames npz> (experiments/tair/eval/score.py --save_frames): DSA and model projections at the DSA frames, saved as
dsa_<view>_<j>.png / model_<view>_<j>.png (256 px), shown next to the 3D view.
Usage: export_web.py <smooth_pred.npz> --domain <domain npz> --out docs/data/<id> --title t --dataset ISLES|TAIR [--n_artery N]
       [--every 4] [--frames f.npz]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

PNG_W, REACH_THR = 2048, 0.05


def png_bytes(path, raw):
    b = np.frombuffer(raw, np.uint8)
    rows = max(int(np.ceil(len(b) / (3 * PNG_W))), 1)
    pad = np.zeros(rows * PNG_W * 3, np.uint8)
    pad[:len(b)] = b
    rgba = np.concatenate([pad.reshape(rows, PNG_W, 3), np.full((rows, PNG_W, 1), 255, np.uint8)], 2)
    Image.fromarray(rgba, "RGBA").save(path, compress_level=9)
    return path.stat().st_size


def gray_png(path, a, gain, size=256):
    """Contrast as a DSA-style image: dark vessels on a light background (value * gain clipped to 1, inverted)."""
    im = Image.fromarray(np.round((1 - np.clip(a * gain, 0, 1)) * 255).astype(np.uint8), "L").resize((size, size), Image.LANCZOS)
    im.save(path, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n_artery", type=int, default=None)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--frames", default=None)
    a = ap.parse_args()
    z = np.load(a.pred)
    att = np.clip(z["att"].astype(np.float32), 0, None)
    times = np.asarray(z["time_s"], float) if "time_s" in z.files else (np.arange(len(att)) + 1) * 0.5 / 128   # no time_s: every NCA step, K = 128 per 0.5 s
    sel = np.arange(a.every - 1, len(att), a.every)
    lo, hi, step = z["grid_lo"].astype(float), z["grid_hi"].astype(float), float(z["grid_step"])
    shape = np.round((hi - lo) / step).astype(int) + 1
    ijk = np.stack(np.unravel_index(z["domain_idx"].astype(np.int64), shape), 1)
    n = len(ijk)
    na = a.n_artery if a.n_artery is not None else int(z["n_artery"]) if "n_artery" in z.files else n
    label = np.where(np.arange(n) < na, 1, 2).astype(np.uint8)
    reached = att.max(0) > REACH_THR
    order = np.r_[np.flatnonzero(reached), np.flatnonzero(~reached)]
    nr = int(reached.sum())
    scale = {}
    q = np.zeros((len(sel), nr), np.uint8)
    for lab, name in ((1, "artery"), (2, "vein")):
        m = label[order[:nr]] == lab
        if not m.any():
            continue
        v = att[:, order[:nr][m]]
        scale[name] = float(np.percentile(v[v > 0.02], 95))
        q[:, m] = np.round(np.clip(v[sel] / scale[name], 0, 1) * 255).astype(np.uint8)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sizes = dict(points=png_bytes(out / "points.png", np.ascontiguousarray(ijk[order].astype(np.int16)).tobytes()),
                 label=png_bytes(out / "label.png", label[order[:nr]].tobytes()),
                 atten=png_bytes(out / "atten.png", np.ascontiguousarray(q).tobytes()))
    cams = np.load(a.domain)["cams"]
    views = {}
    for i, vn in ((0, "lat"), (1, "pa")):
        U = cams[i][2] / np.linalg.norm(cams[i][2])
        V = -cams[i][3] / np.linalg.norm(cams[i][3])
        views[vn] = dict(right=U.round(5).tolist(), up=V.round(5).tolist(), toward_viewer=(-np.cross(V, U)).round(5).tolist())
    meta = dict(title=a.title, dataset=a.dataset, step=step, origin=lo.tolist(), n=n, n_reached=nr,
                n_artery=int((label[order[:nr]] == 1).sum()), n_vein=int((label[order[:nr]] == 2).sum()), frames=int(len(sel)),
                time_s=[round(float(t), 4) for t in times[sel]], scale=scale, lit=0.08, views=views, png_w=PNG_W,
                center=(lo + ijk[order[:nr]].mean(0) * step).round(2).tolist())
    if a.frames:
        f = np.load(a.frames)
        meta["dsa"] = dict(times_s=[round(float(t), 4) for t in f["times_s"]], n=int(len(f["times_s"])))
        for vn in ("lat", "pa"):
            tgt, prd = f[f"tgt_{vn}"].astype(np.float32), f[f"pred_{vn}"].astype(np.float32)   # float32: a float16 percentile overflows
            gain = 1.0 / max(float(np.percentile(tgt, 99.5)), 1e-3)     # same gain for DSA and model: one shared scale
            for j in range(len(f["times_s"])):
                gray_png(out / f"dsa_{vn}_{j:02d}.png", tgt[j], gain)
                gray_png(out / f"model_{vn}_{j:02d}.png", prd[j], gain)
    meta["bytes"] = sizes
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{a.title}: {nr} reached of {n} voxels, {len(sel)} frames; PNG MB {({k: round(v / 1e6, 2) for k, v in sizes.items()})}", flush=True)


if __name__ == "__main__":
    main()
