"""0.5 mm injected-side artery domain of one TAIR patient, with tube bridges, plus the case.json for the trainer.

  1. merged labels (merge_segs.py), flipped along axis 1. Fate of each TopBrain label for the pair's injected side:
       keep   injected ICA, M1, M2, M3, AChA, OA; both A1A2 and A3; Acom; 3rd-A2/A3; 99 (vessel piece without a TopBrain label)
       cond   injected Pcom, P1P2, P3P4: kept only if 26-connected to the seed (fetal-type PCA)
       drop   contralateral anterior and posterior branches; BA, VA, SCA, AICA, PICA; external carotid branches (35-42)
  2. 0.5 mm cells on the kept vessel bounding box + 5 mm (nca_vessel.sampling.cell_mask); cell label = most common voxel label
  3. seed (carotid_root) = lowest point of the largest 26-connected piece of the injected TopBrain ICA
  4. sdist = signed distance to the HD-BET brain mask (mm, + inside, -99 outside the MRA)
  5. cameras from M_tto_native (SDD 1020 mm, 512 px / 0.6 mm)
  6. tube bridges (nca_vessel.bridges): path cost through the TOF-MRA, no veins, lit test on all DSA frames after onset
Writes <out>/<pid>_artery_domain.npz, <pid>_artery_bridges.npz, <pid>_domain.summary.json and <pid>_case.json.
Usage: build_domain.py <pid> --tair d --segs d --merged d --reg d --dsa_dir d --out d [--lit_dsa_dir d]
  --dsa_dir is written to case.json (training); --lit_dsa_dir (default --dsa_dir) is used only for the bridges' DSA-lit test. The
  paper's domains used the runs built without --corrections for that test (differs only for 00074 and 00141).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nca_vessel import bridges as BR, brain, domain as DOM                  # noqa: E402
from nca_vessel.geometry import Grid, camera_from_pose                        # noqa: E402
from nca_vessel.sampling import cell_lookup, cell_mask                        # noqa: E402
from common import ICA, SDD, UNLABELED, VIEWS, flipped_image, mra_path, pair, world_of_ijk, write_json   # noqa: E402

STEP, MARGIN_MM = 0.5, 5.0
PAIRS = {"ICA": (4, 6), "M1": (5, 7), "M2": (17, 19), "M3": (18, 20), "AChA": (31, 32), "OA": (33, 34), "A1A2": (11, 12), "A3": (13, 14),
         "Pcom": (8, 9), "P1P2": (2, 3), "P3P4": (21, 22), "VA": (23, 24), "SCA": (25, 26), "AICA": (27, 28), "PICA": (29, 30),
         "ECA": (35, 36), "STA": (37, 38), "MaxA": (39, 40), "MMA": (41, 42)}


def fates(side):
    """TopBrain label -> keep / cond / drop for the injected side ('R' or 'L')."""
    i, c = (0, 1) if side == "R" else (1, 0)
    f = {}
    for n in ("ICA", "M1", "M2", "M3", "AChA", "OA"):
        f[PAIRS[n][i]], f[PAIRS[n][c]] = "keep", "drop"
    for n in ("A1A2", "A3"):
        f[PAIRS[n][0]] = f[PAIRS[n][1]] = "keep"
    for l in (10, 15, 16, UNLABELED):
        f[l] = "keep"
    for n in ("Pcom", "P1P2", "P3P4"):
        f[PAIRS[n][i]], f[PAIRS[n][c]] = "cond", "drop"
    f[1] = "drop"
    for n in ("VA", "SCA", "AICA", "PICA", "ECA", "STA", "MaxA", "MMA"):
        f[PAIRS[n][0]] = f[PAIRS[n][1]] = "drop"
    assert sorted(f) == list(range(1, 43)) + [UNLABELED]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    ap.add_argument("--tair", required=True, help="TAIR dataset root (<pid>/SCANS/MRA-H_defaced.nii.gz)")
    ap.add_argument("--segs", required=True, help="folder with topbrain/<pid>.nii.gz")
    ap.add_argument("--merged", required=True, help="folder with <pid>_merged_labels.nii.gz (merge_segs.py)")
    ap.add_argument("--reg", required=True, help="registration folder (poses.json, pairs.csv, HD-BET masks)")
    ap.add_argument("--dsa_dir", required=True, help="the patient's DSA runs (build_dsa_dataset.py), written to case.json")
    ap.add_argument("--lit_dsa_dir", default=None, help="DSA runs for the bridges' lit test (default --dsa_dir)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pid, out = a.pid, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key, p = pair(a.reg, pid)
    side = p["side"]
    F = fates(side)

    lab_img = flipped_image(Path(a.merged) / f"{pid}_merged_labels.nii.gz")
    mra_img = flipped_image(mra_path(a.tair, pid))
    tb_img = flipped_image(Path(a.segs) / "topbrain" / f"{pid}.nii.gz")
    lab = np.asanyarray(lab_img.dataobj).astype(np.int16)
    keepable = np.isin(lab, [l for l in np.unique(lab) if l > 0 and F[int(l)] in ("keep", "cond")])
    lab_k = np.where(keepable, lab, 0).astype(np.int16)

    W = world_of_ijk(mra_img, np.argwhere(keepable))
    g = Grid(lo=tuple(np.floor(W.min(0) / STEP) * STEP - MARGIN_MM), hi=tuple(np.ceil(W.max(0) / STEP) * STEP + MARGIN_MM), step=STEP)
    idx = np.flatnonzero(cell_mask(lab_img, lab_k, g))
    clab = cell_lookup(lab_img, lab_k, g.points_of(idx)).astype(np.int16)
    assert (clab > 0).all()

    tb = np.rint(np.asanyarray(tb_img.dataobj)).astype(np.int16)
    cl, _ = ndimage.label(tb == ICA[side], np.ones((3, 3, 3), int))
    assert cl.max() > 0, f"no TopBrain {side}-ICA voxels"
    Wica = world_of_ijk(mra_img, np.argwhere(cl == (np.argmax(np.bincount(cl.ravel())[1:]) + 1)))
    root = Wica[np.argmin(Wica[:, 2])]

    keep = [l for l, f in F.items() if f == "keep"]
    cond = [l for l, f in F.items() if f == "cond"]
    km = DOM.select(g, idx, clab, keep, cond, root)
    idx_k, lab_kc = idx[km], clab[km]
    pts_k = g.points_of(idx_k)

    bet_img = flipped_image(Path(a.reg) / "mra" / "hdbet_brain_masks" / f"{pid}_bet.nii.gz")
    bet = np.asanyarray(bet_img.dataobj) > 0
    sd = brain.from_mask(bet_img, bet, pts_k)
    cams = np.full((4, 4, 3), np.nan)
    for v, view in enumerate(VIEWS):
        cams[v] = np.array(camera_from_pose(matrix=p["views"][view]["M_tto_native"], sdd=SDD))
    mp = {r["pid"]: r for r in csv.DictReader(open(Path(a.reg) / "pairs.csv"))}[pid]
    reg = np.array([float(mp["mpcd_tto_lateral_mm"]), float(mp["mpcd_tto_frontal_mm"]), np.nan, np.nan])
    z = dict(domain_idx=idx_k.astype(np.int32), sdist=sd.astype(np.float16), cams=cams, runs=np.array(["a", "b", "", ""]),
             carotid_root=root, carotid_side=1 if side == "R" else 2, reg_loss=reg, grid_lo=g.lo, grid_hi=g.hi, grid_step=g.step)

    # tube bridges: TOF-MRA path cost, no veins, lit on all frames after onset
    mra = np.asanyarray(mra_img.dataobj).astype(np.float32)
    dsa = [dict(np.load(Path(a.lit_dsa_dir or a.dsa_dir) / f"{r}.npz")) for r in ("a", "b")]
    lit = BR.lit_cells(pts_k, [tuple(cams[0]), tuple(cams[1])], dsa, n_frames=None)
    bi, blab, bsum = BR.build(g, idx_k, np.ones(len(idx_k), bool), lab_kc, [], mra_img, mra, lit, root)
    zb = BR.merge(z, bi, brain.from_mask(bet_img, bet, g.points_of(bi)) if len(bi) else np.zeros(0))
    np.savez_compressed(out / f"{pid}_artery_domain.npz", **zb)
    np.savez_compressed(out / f"{pid}_artery_bridges.npz", world_mm=g.points_of(bi).astype(np.float32), flat_idx=bi, label=blab)
    write_json(out / f"{pid}_domain.summary.json", dict(pid=pid, pair=key, side=side, grid_lo=g.lo.tolist(), grid_hi=g.hi.tolist(),
               n_cells_all=len(idx), n_cells_kept=int(km.sum()), carotid_root=root.tolist(), bridges=bsum,
               n_domain=int(len(zb["domain_idx"])), reg_error_mm=dict(lateral=reg[0], frontal=reg[1])))
    (out / f"{pid}_case.json").write_text(json.dumps(dict(pid=pid, artery_domain=f"{pid}_artery_domain.npz",
                                                          artery_bridges=f"{pid}_artery_bridges.npz",
                                                          dsa_dir=str(Path(a.dsa_dir).resolve()), arterial_phase_only=True), indent=1))
    print(f"{pid}: {int(km.sum())} kept cells, {len(bi)} bridge cells, {bsum['by_status']}", flush=True)


if __name__ == "__main__":
    main()
