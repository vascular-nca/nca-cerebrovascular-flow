"""Projection agreement of one TAIR patient: the arterial NCA (train_artery.py outputs) re-rendered with the training projector vs the
arterial-phase DSA training target, frames 1..J of both views (in-sample fit). Metric definitions: nca_vessel/metrics.py.
The re-render must reproduce the saved training loss (within 2 %).
Regions per view: all = whole 512 x 512 image; reach = pixels the MRA artery domain projects to; artery = DSA artery mask & reach.
Frame times: screen-capture video time of each DSA frame (video_frame_index / 29.97 s).
Writes <out>/<pid>.json with views.{lat,pa}.{dice, image, timing}.
Usage: score.py <case.json> --run <dir>/<pid>_artery --out <dir>      (reads <run>.json, <run>.pt, <run>_pred.npz)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nca_vessel import metrics as M                          # noqa: E402
from nca_vessel.case import Case, setup                      # noqa: E402
from nca_vessel.train_artery import loss_weights, render_loss   # noqa: E402

FPS = 29.97


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_frames", action="store_true", help="also save the DSA target and model projections (<pid>_frames.npz)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    case = Case(a.case)
    info = json.loads(Path(a.run + ".json").read_text())
    S = setup(case, "artery", int(info["K"]), dev)
    J = S["J"]
    assert J == info["J"], f"J {J} vs run {info['J']}"
    pz = np.load(a.run + "_pred.npz")
    assert np.array_equal(pz["domain_idx"], S["d"]["idx"].astype(np.int32)), "prediction was made on another domain"
    if "att_steps" in pz.files:
        att, idx = pz["att_steps"], [list(pz["idx_a"]), list(pz["idx_b"])]
    else:                                                     # one state per frame, shared by both views (uniform frame times)
        att, idx = pz["att"], [list(range(J)), list(range(J))]
    att = torch.as_tensor(att.astype(np.float32), device=dev)
    log_k = torch.load(a.run + ".pt", map_location="cpu")["log_k"].to(dev)
    with torch.no_grad():
        loss, pred = render_loss(S, att, log_k, loss_weights(S, dev), idx)
    rel = abs(float(loss) - info["train_loss"]) / max(info["train_loss"], 1e-9)
    print(f"{case.pid}: re-rendered loss {float(loss):.5f} vs training {info['train_loss']:.5f} (rel {rel:.4f})", flush=True)
    assert rel < 0.02, "re-rendered prediction does not reproduce the training loss"
    res = dict(pid=case.pid, J=int(J), train_loss=info["train_loss"], rerender_loss=float(loss), views={})
    frames = {}
    for v, (vn, run) in enumerate((("lat", "a"), ("pa", "b"))):
        t = S["tgt"][v].cpu().numpy().astype(np.float32)
        p = np.concatenate([np.zeros((1,) + t.shape[1:], np.float32), pred[v].cpu().numpy().astype(np.float32)])
        reach = S["reach"][v].cpu().numpy()
        art = S["art"][v].cpu().numpy() & reach
        u = np.load(case.file("dsa_dir") / f"{run}.npz")["video_frame_index"].astype(int)
        on = S["views"][v]["onset"]
        times = (u[on - 1:on + J] - u[on - 1]) / FPS
        full = np.ones_like(reach, bool)
        model_t = S["views"][v]["times"][on - 1:on + J] - S["views"][v]["times"][on - 1]     # the frames' times on the model clock
        frames[vn] = (t, p, model_t)
        res["views"][vn] = dict(
            reach_frac=round(float(reach.mean()), 4), times_s=[round(float(x), 3) for x in times],
            dice=M.dice_scores(t, p, dict(all=full, reach=reach)),
            image=M.image_scores(t, p, dict(all=full, reach=reach, artery=art)),
            timing=M.timing_scores(t, p, dict(all=full, reach=reach, artery=art), times))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{case.pid}.json").write_text(json.dumps(res, indent=1))
    if a.save_frames:                                         # DSA target and model projection at frames 0..J (for the project page)
        assert np.allclose(frames["lat"][2], frames["pa"][2]), "views have different model-clock frame times"
        np.savez_compressed(out / f"{case.pid}_frames.npz", times_s=np.asarray(frames["lat"][2]),
                            **{f"{k}_{vn}": frames[vn][i].astype(np.float16) for vn in ("lat", "pa") for i, k in ((0, "tgt"), (1, "pred"))})
    print(json.dumps({vn: {k: res["views"][vn]["image"][k] for k in ("model_artery_dice0", "model_artery_ncc")} for vn in ("lat", "pa")}), flush=True)


if __name__ == "__main__":
    main()
