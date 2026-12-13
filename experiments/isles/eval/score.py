"""Projection agreement of one ISLES'24 patient: the stitched artery + vein rendering (train_vein.py's <pid>_stitch_pred.npz) vs the DSA
training target, frames 1..J of both views (in-sample fit). Metric definitions: nca_vessel/metrics.py.
Regions per view: all = whole 512 x 512 image; reach = pixels the artery or vein domain projects to; artery = DSA artery mask & reach;
vein = projected vein domain minus the DSA artery mask, & reach. Frame times come from the DSA dataset (times_s, else 0.5 s apart).
Writes <out>/<pid>.json with views.{lat,pa}.{dice, image, timing}.
Usage: score.py <case.json> --pred <pid>_stitch_pred.npz --out <dir> [--save_frames]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nca_vessel import metrics as M                          # noqa: E402
from nca_vessel.case import Case, setup, vein_pixels         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--save_frames", action="store_true", help="also save the DSA target and model projections (<pid>_frames.npz)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    case = Case(a.case)
    S = setup(case, "artery", a.K, dev)
    J = S["J"]
    vreach = vein_pixels(case, S["cams"], dev)
    z = np.load(a.pred)
    img = [z["lat"].astype(np.float32), z["pa"].astype(np.float32)]
    assert img[0].shape[0] == J + 1, f"prediction has {img[0].shape[0]} frames, expected J + 1 = {J + 1}"
    res, frames = dict(pid=case.pid, J=int(J), views={}), {}
    for v, vn in ((0, "lat"), (1, "pa")):
        t = S["tgt"][v].cpu().numpy().astype(np.float32)
        reach = (S["reach"][v] | vreach[v]).cpu().numpy()
        art = S["art"][v].cpu().numpy() & reach
        vein = S["vpx"][v].cpu().numpy() & reach
        on = S["views"][v]["onset"]
        times = S["views"][v]["times"][on - 1:on + J]
        times = times - times[0]
        frames[vn] = (t, img[v], times)
        full = np.ones_like(reach, bool)
        res["views"][vn] = dict(
            reach_frac=round(float(reach.mean()), 4), times_s=[round(float(x), 3) for x in times],
            dice=M.dice_scores(t, img[v], dict(all=full, reach=reach)),
            image=M.image_scores(t, img[v], dict(all=full, reach=reach, artery=art, vein=vein)),
            timing=M.timing_scores(t, img[v], dict(all=full, artery=art, vein=vein, reach=reach), times))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{case.pid}.json").write_text(json.dumps(res, indent=1))
    if a.save_frames:                                         # DSA target and model projection at frames 0..J (for the project page)
        assert np.allclose(frames["lat"][2], frames["pa"][2]), "views have different frame times"
        np.savez_compressed(out / f"{case.pid}_frames.npz", times_s=np.asarray(frames["lat"][2]),
                            **{f"{k}_{vn}": frames[vn][i].astype(np.float16) for vn in ("lat", "pa") for i, k in ((0, "tgt"), (1, "pred"))})
    print(json.dumps({vn: {k: res["views"][vn]["image"][k] for k in ("model_reach_dice0", "model_reach_ncc")} for vn in ("lat", "pa")}), flush=True)


if __name__ == "__main__":
    main()
