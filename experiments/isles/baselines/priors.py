"""Geometry-only arrival priors (flood fill, transit physics, network physics; baselines/priors.py) on one patient's arterial NCA domain.
Nothing here reads a DSA image. The domain is the artery columns of the stitched NCA prediction (same voxels and order as the NCA).
Writes <out>/<pid>_prior_arrival.npz (floodfill, simplephys, poiseuille, points, radius_mm) and <pid>_priors.json.
Usage: priors.py <case.json> --pred <pid>_stitch_smooth_pred.npz --out <dir> [--n_artery N]
"""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import common as C                                                        # noqa: E402
from baselines import priors as P                                        # noqa: E402
from nca_vessel.sampling import local_radius, nearest_lookup             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_artery", type=int, default=None, help="artery column count, if the prediction file does not store it")
    a = ap.parse_args()
    case, pts, seed, _, _, _ = C.load(a.case, a.pred, a.n_artery)
    img = nib.load(case.file("semantic_labels"))
    arr = np.asarray(img.dataobj)
    r_at = nearest_lookup(img, local_radius((arr >= 1) & (arr <= 21), np.array(img.header.get_zooms()[:3], float)), pts)
    bf = case.file("artery_bridges")
    is_bridge = np.zeros(len(pts), bool)
    if bf is not None:
        bset = {tuple(q) for q in np.round(np.load(bf)["world_mm"] / 0.5).astype(int)}
        is_bridge = np.array([tuple(q) in bset for q in np.round(pts / 0.5).astype(int)])
    rad = P.voxel_radius(r_at, pts, is_bridge)
    arr_t, info = P.arrivals(pts, seed, rad)
    info.update(pid=case.pid, n_bridge=int(is_bridge.sum()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{case.pid}_prior_arrival.npz", points=pts.astype(np.float32), radius_mm=rad, **arr_t)
    C.write_json(out / f"{case.pid}_priors.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    main()
