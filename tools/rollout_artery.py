"""Roll a trained arterial NCA forward and save its 3D contrast at fine time steps (for figures, GIFs and the project page).

The rollout is the deterministic evaluation rollout (every cell updates with the expected fire rate), the same one used for the training
loss report and the saved predictions. Saves every --stride steps (16 = 1/16 s at K = 128 steps per 0.5 s), up to the last DSA frame.
Writes <run>_smooth_pred.npz: att (T, n) float16, time_s (T,), n_artery, domain_idx, grid_lo, grid_hi, grid_step, carotid_root.
Usage: rollout_artery.py <case.json> --run <dir>/<pid>_artery [--stride 16] [--out f.npz]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nca_vessel.case import FRAME_S, Case, common_npz, setup     # noqa: E402
from nca_vessel.model import ArteryNCA                            # noqa: E402
from nca_vessel.train_artery import schedule                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--run", required=True)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--out", default=None, help="output npz (default: <run>_smooth_pred.npz)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.loads(Path(a.run + ".json").read_text())
    K = int(info["K"])
    case = Case(a.case)
    S = setup(case, "artery", K, dev)
    _, _, union, _ = schedule(S, K)
    last = union[-1]
    save = list(range(a.stride, last + 1, a.stride))
    model = ArteryNCA().to(dev)
    model.load_state_dict(torch.load(a.run + ".pt", map_location=dev, weights_only=False)["model"])
    model.eval()
    with torch.no_grad():
        att = model.rollout(S["static"], S["seed"], S["tabs"], S["ops"], last, set(save), train=False, use_ckpt=False)
    att = np.clip(np.stack([x.cpu().numpy() for x in att]), 0, 1).astype(np.float16)
    np.savez_compressed(a.out or (a.run + "_smooth_pred.npz"), att=att, time_s=np.array(save) * FRAME_S / K, n_artery=S["n"], **common_npz(S))
    print(f"{case.pid}: {len(save)} states, {S['n']} voxels, last {save[-1] * FRAME_S / K:.2f} s", flush=True)


if __name__ == "__main__":
    main()
