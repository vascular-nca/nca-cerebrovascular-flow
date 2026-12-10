"""NCA domains of one ISLES'24 patient (0.5 mm grids, 512 px cameras).

Inputs:
  --semantic   multi-class vessel segmentation of the CTA (SemanticVessel classes: 1-21 arteries, 22 veins; odd = right, even = left)
  --carotid    carotid segmentation of the CTA (label 1 / 2 = the two carotids) used for the seed point and the injected side
  --cta        the CTA (Hounsfield units): brain surface distance and the bridge path cost
  --registration registration.json (make_registration.py)
  --dsa_dir    the patient's DSA runs (build_dsa_dataset.py) used for training (written to case.json)
  --lit_dsa_dir  optional DSA runs for the DSA-lit test of the bridges (default --dsa_dir). The paper's domains used the runs
               built with build_dsa_dataset.py --no_onset_fix
Steps:
  1. vessel cells (artery | vein) on the artery grid (x -100..100, y -95..75, z -40..90 mm) and on a grid extended down to z = -85 mm
     (so the veins reach their outflow at the skull base)
  2. seed = the highest point of the injected carotid segmentation; cameras from the registration with each run's true SDD
  3. injected side: the ICA class the injected carotid lies on decides the side;
       keep  injected ICA, M1, M2+, A1, A2+; AComm; contralateral A1, A2+; all veins; unlabeled cells
       cond  injected PComm, P1, P2+, other artery (21): only if connected to the seed
       drop  contralateral ICA, M1, M2+, PComm, P1, P2+; vertebral and basilar arteries
  4. tube bridges on the arteries (veins impassable), lit test on DSA frames 1..8
Writes <out>/<pid>_artery_domain.npz (arteries + veins of the artery grid, bridged), <pid>_artery_bridges.npz, <pid>_vein_domain.npz,
<pid>_brain_sdist.npy (vein grid, for the tissue stage), <pid>_domain.summary.json, and <pid>_case.json for the trainers.
Usage: build_domain.py <pid> --semantic f --carotid f --cta f --registration f --dsa_dir d --out d [--lit_dsa_dir d]
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nca_vessel import bridges as BR, brain, domain as DOM                  # noqa: E402
from nca_vessel.geometry import Grid, camera_from_pose                        # noqa: E402
from nca_vessel.sampling import cell_lookup, cell_mask                        # noqa: E402

STEP = 0.5
ART_GRID = dict(lo=(-100, -95, -40), hi=(100, 75, 90))
VEIN_GRID = dict(lo=(-100, -95, -85), hi=(100, 75, 90))
VEIN = 22
LIT_FRAMES = 8


def rules(inj):
    """SemanticVessel classes (keep, cond, drop) for injected side inj (0 = right, 1 = left)."""
    side = lambda lr, ll, ipsi: (lr, ll)[inj if ipsi else 1 - inj]
    keep = [side(*p, 1) for p in ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10))] + [11, side(7, 8, 0), side(9, 10, 0), 22, 0]
    cond = [side(19, 20, 1), side(15, 16, 1), side(17, 18, 1), 21]
    drop = [side(1, 2, 0), side(3, 4, 0), side(5, 6, 0), side(19, 20, 0), side(15, 16, 0), side(17, 18, 0), 12, 13, 14]
    assert sorted(keep + cond + drop) == list(range(23))
    return keep, cond, drop


def carotid_points(img, label, step=1):
    arr = np.asarray(img.dataobj)
    ijk = np.argwhere(arr == label)[::step]
    center = (np.array(img.shape) - 1) / 2.0
    return (img.affine[:3, :3] @ (ijk - center).T).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    for k in ("semantic", "carotid", "cta", "registration", "dsa_dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--lit_dsa_dir", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    reg = json.loads(Path(a.registration).read_text())
    sem = nib.load(a.semantic); sem_arr = np.asarray(sem.dataobj)
    av = np.where((sem_arr > 0) & (sem_arr != VEIN), 1, np.where(sem_arr == VEIN, 2, 0)).astype(sem_arr.dtype)
    cta = nib.load(a.cta)
    car = carotid_points(nib.load(a.carotid), int(reg["carotid_label"]))
    root = car[np.argmax(car[:, 2])]
    cams = np.array([np.array(camera_from_pose(v["rotation"], v["translation"], sdd=v["sdd"])) if (v and r) else np.full((4, 3), np.nan)
                     for v, r in zip(reg["views"], reg["runs"])])
    reg_loss = np.array([np.nan if x is None else x for x in reg["reg_loss"]], float)
    # injected side: the ICA class (1 = right, 2 = left) most of the injected carotid lies on
    cl = cell_lookup(sem, sem_arr, car)
    n_r, n_l = int((cl == 1).sum()), int((cl == 2).sum())
    inj = 0 if n_r >= n_l else 1
    keep, cond, _ = rules(inj)
    summary = dict(pid=a.pid, injected_side="R" if inj == 0 else "L", carotid_on_ica_r=n_r, carotid_on_ica_l=n_l)

    doms = {}
    for name, gk in (("artery", ART_GRID), ("vein", VEIN_GRID)):
        g = Grid(step=STEP, **gk)
        idx = np.flatnonzero(cell_mask(sem, av, g))
        pts = g.points_of(idx)
        sd_grid = brain.from_cta_on_grid(cta, g)
        if name == "vein":
            np.save(out / f"{a.pid}_brain_sdist.npy", sd_grid)
        lab = cell_lookup(sem, sem_arr, pts).astype(int)
        km = DOM.select(g, idx, lab, keep, cond, root, artery_classes=list(range(1, 22)))
        z = dict(domain_idx=idx[km].astype(np.int32), sdist=sd_grid[idx[km]].astype(np.float16), cams=cams, runs=np.array(reg["runs"]),
                 carotid_root=root, carotid_side=int(reg["carotid_label"]), reg_loss=reg_loss, grid_lo=g.lo, grid_hi=g.hi, grid_step=g.step)
        doms[name] = (g, z, lab[km])
        summary[f"{name}_cells"] = int(km.sum())

    # tube bridges on the artery grid
    g, za, sa = doms["artery"]
    gv, zv, sv = doms["vein"]
    idx_a = za["domain_idx"].astype(np.int64)
    amask = (sa >= 1) & (sa <= 21)

    def flat_of(pts):
        f, ok = g.flat_of_world(pts)
        return np.where(ok, f, -1)
    vein_flat = set(flat_of(g.points_of(idx_a[sa == VEIN])).tolist()) | set(flat_of(gv.points_of(zv["domain_idx"].astype(np.int64)[sv == VEIN])).tolist())
    runs = [np.load(Path(a.lit_dsa_dir or a.dsa_dir) / f"{za['runs'][v]}.npz") for v in (0, 1)]
    ap_ = g.points_of(idx_a[amask])
    lit = BR.lit_cells(ap_, [tuple(za["cams"][v]) for v in (0, 1)], runs, LIT_FRAMES)
    cta_arr = np.asarray(cta.dataobj).astype(np.float32)
    bi, blab, bsum = BR.build(g, idx_a, amask, sa[amask], vein_flat, cta, cta_arr, lit, root)
    sd_b = brain.from_cta(cta, g.points_of(bi)).astype(np.float16) if len(bi) else np.zeros(0, np.float16)
    zb = BR.merge(za, bi, sd_b)
    np.savez_compressed(out / f"{a.pid}_artery_domain.npz", **zb)
    np.savez_compressed(out / f"{a.pid}_artery_bridges.npz", world_mm=g.points_of(bi).astype(np.float32), flat_idx=bi, label=blab)
    np.savez_compressed(out / f"{a.pid}_vein_domain.npz", **zv)
    summary["bridges"] = bsum
    (out / f"{a.pid}_domain.summary.json").write_text(json.dumps(summary, indent=1))
    case = dict(pid=a.pid, artery_domain=f"{a.pid}_artery_domain.npz", artery_bridges=f"{a.pid}_artery_bridges.npz",
                vein_domain=f"{a.pid}_vein_domain.npz", labels_from_semantic=True,
                semantic_labels=str(Path(a.semantic).resolve()), brain_sdist=f"{a.pid}_brain_sdist.npy", dsa_dir=str(Path(a.dsa_dir).resolve()))
    (out / f"{a.pid}_case.json").write_text(json.dumps(case, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
