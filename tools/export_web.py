"""Export one rollout for the project page (docs/): voxel positions, compartment labels and per-frame contrast as gzip-compressed
little-endian binaries, so the page can start playing after the first chunk of frames (see docs/DATA_FORMAT.md).

  points.bin     int16 (n, 3) voxel indices (i, j, k) on the 0.5 mm grid relative to meta.origin; reached voxels first (contrast > 0.05
                 at some time, ordered by the frame they first pass it), then the rest of the domain
  label.bin      uint8 per reached voxel: 1 artery, 2 vein
  atten_<c>.bin  uint8 (frames of chunk c, n_reached): contrast / scale of its compartment (scale = 95th percentile of contrast > 0.02),
                 time-differenced within the chunk: the first frame as is, then each frame minus the previous one (mod 256)
  context.bin    optional int16 (m, 3): whole-segmentation vessel cells outside the domain (tools/vessel_cells.py), same indexing
  meta.json      grid origin + step, counts, frame times, chunking, per-compartment scale, view axes (lateral and PA directions)
Optional --frames <score frames npz> (experiments/tair/eval/score.py --save_frames): DSA and model projections at the DSA frames, saved as
dsa_<view>_<j>.png / model_<view>_<j>.png (256 px), shown next to the 3D view.
Usage: export_web.py <smooth_pred.npz> --domain <domain npz> --out docs/data/<id> --title t --dataset ISLES|TAIR [--n_artery N]
       [--every 4] [--chunk 16] [--context cells.npz] [--frames f.npz] [--blank_dsa lat:x0,y0,x1,y1]
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

REACH_THR = 0.05


def write_gz(path, arr):
    path.write_bytes(gzip.compress(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes(), 9, mtime=0))
    return path.stat().st_size


def gray_png(path, a, gain, size=256, blank=()):
    """Contrast as a DSA-style image: dark vessels on a light background (value * gain clipped to 1, inverted)."""
    im = Image.fromarray(np.round((1 - np.clip(a * gain, 0, 1)) * 255).astype(np.uint8), "L").resize((size, size), Image.LANCZOS)
    for box in blank:
        im.paste(255, box)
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
    ap.add_argument("--chunk", type=int, default=16, help="frames per atten file; the page plays once the first one is loaded")
    ap.add_argument("--context", default=None, help="tools/vessel_cells.py output on the same grid")
    ap.add_argument("--frames", default=None)
    ap.add_argument("--blank_dsa", action="append", default=[], metavar="VIEW:X0,Y0,X1,Y1",
                    help="blank a box (256 px image coordinates) in every DSA image of a view, e.g. lettering on equipment")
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
    above = att > REACH_THR
    reached = above.any(0)
    first = np.where(reached, above.argmax(0), len(att))
    rch = np.flatnonzero(reached)
    order = np.r_[rch[np.argsort(first[rch], kind="stable")], np.flatnonzero(~reached)]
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
    for old in list(out.glob("*.png")) + list(out.glob("*.bin")):      # earlier exports (incl. the PNG-packed format)
        old.unlink()
    sizes = dict(points=write_gz(out / "points.bin", ijk[order].astype(np.int16)),
                 label=write_gz(out / "label.bin", label[order[:nr]]))
    chunks = []
    for c, s in enumerate(range(0, len(sel), a.chunk)):
        blk = q[s:s + a.chunk]
        d = blk.copy()
        d[1:] = blk[1:] - blk[:-1]                                        # uint8: wraps mod 256, the page adds back the same way
        sizes[f"atten_{c}"] = write_gz(out / f"atten_{c}.bin", d)
        chunks.append(dict(file=f"atten_{c}.bin", first=int(s), frames=int(len(blk))))
    n_ctx = 0
    if a.context:
        cz = np.load(a.context)
        assert np.allclose(cz["grid_lo"], lo) and float(cz["grid_step"]) == step, "context grid differs from the rollout grid"
        cij = cz["ijk"].astype(np.int64)
        off = np.minimum(cij.min(0), 0)
        dims = np.maximum(cij.max(0), ijk.max(0)) - off + 1
        inside = np.isin(np.ravel_multi_index(tuple((cij - off).T), dims), np.ravel_multi_index(tuple((ijk - off).T), dims))
        ctx = cij[~inside]
        n_ctx = int(len(ctx))
        sizes["context"] = write_gz(out / "context.bin", ctx.astype(np.int16))
    cams = np.load(a.domain)["cams"]
    views = {}
    for i, vn in ((0, "lat"), (1, "pa")):
        U = cams[i][2] / np.linalg.norm(cams[i][2])
        V = -cams[i][3] / np.linalg.norm(cams[i][3])
        views[vn] = dict(right=U.round(5).tolist(), up=V.round(5).tolist(), toward_viewer=(-np.cross(V, U)).round(5).tolist())
    meta = dict(title=a.title, dataset=a.dataset, format=2, step=step, origin=lo.tolist(), n=n, n_reached=nr,
                n_artery=int((label[order[:nr]] == 1).sum()), n_vein=int((label[order[:nr]] == 2).sum()), frames=int(len(sel)),
                time_s=[round(float(t), 4) for t in times[sel]], chunks=chunks, n_context=n_ctx, scale=scale, lit=0.08, views=views,
                center=(lo + ijk[order[:nr]].mean(0) * step).round(2).tolist())
    if a.frames:
        f = np.load(a.frames)
        meta["dsa"] = dict(times_s=[round(float(t), 4) for t in f["times_s"]], n=int(len(f["times_s"])))
        for vn in ("lat", "pa"):
            tgt, prd = f[f"tgt_{vn}"].astype(np.float32), f[f"pred_{vn}"].astype(np.float32)   # float32: a float16 percentile overflows
            gain = 1.0 / max(float(np.percentile(tgt, 99.5)), 1e-3)     # same gain for DSA and model: one shared scale
            blank = [tuple(int(x) for x in b.split(":")[1].split(",")) for b in a.blank_dsa if b.split(":")[0] == vn]
            for j in range(len(f["times_s"])):
                gray_png(out / f"dsa_{vn}_{j:02d}.png", tgt[j], gain, blank=blank)
                gray_png(out / f"model_{vn}_{j:02d}.png", prd[j], gain)
    meta["bytes"] = sizes
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    first_mb = (sizes["points"] + sizes["label"] + sizes["atten_0"]) / 1e6
    print(f"{a.title}: {nr} reached of {n} voxels, {len(sel)} frames in {len(chunks)} chunks, {n_ctx} context cells; "
          f"MB to first play {first_mb:.2f}, total {sum(sizes.values()) / 1e6:.2f}", flush=True)


if __name__ == "__main__":
    main()
