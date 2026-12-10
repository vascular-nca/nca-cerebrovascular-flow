"""Arterial contrast over time, one ISLES'24 patient: DSA vs the NCA and the three geometry-only baselines (paper, cohort-curve figure).

DSA clock: the priors have no time scale, so each prior's arrivals are mapped linearly so that their 1st / 99th percentiles land on the
1st / 99th percentiles of the DSA back-projection arrivals (common.backprojection) on the same voxels.
Filling rules (baselines/outflow.py):
  floodfill   filled from its clock arrival s for D s, D = half-max width of the carotid DSA curve (mean of the two views)
  simplephys  transit physics, laminar advection of the carotid DSA inlet (half-max rise at the clock start), front at s
  poiseuille  network physics, same washout model
  nca         the NCA arterial concentration, interpolated to the DSA frame times
  backproj_step  reference: filled from its back-projected DSA arrival on (step, no washout)
Pixels summed per view (arterial pixels only):
  A = DSA artery mask & projected arterial domain (dilated 1 px) & ~projected veins (dilated 2 px) & ~burned-in text
  tot = A & projected territories above the skull base; mca = A & injected-MCA-only region (common.regions)
  DSA at A = unclipped subtracted frame minus a local background (box mean of a ring of non-vessel pixels around the vessels, per frame);
  models are rendered through the same camera onto the same pixels with the cone-beam weight per voxel, no background.
Writes <out>/<pid>.json (curves at every DSA frame; scored by pool.py).
Usage: curves.py <case.json> --pred <pid>_stitch_smooth_pred.npz --priors <pid>_prior_arrival.npz --cta <pid>_0000.nii.gz
                 --dsa_raw <dir of <pid>_<run>_0000.nii.gz> --out <dir> [--injected_side R|L] [--n_artery N]
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import common as C                                                        # noqa: E402
from baselines import outflow as OF                                      # noqa: E402

PRIORS = ("floodfill", "simplephys", "poiseuille")
Q_LO, Q_HI = 1.0, 99.0
DOM_DIL, VEIN_DIL, RING_OUT, RING_IN, BOX = 1, 2, 6, 2, 21


def injected_side(case, arg):
    if arg:
        return arg
    f = case.path.parent / f"{case.pid}_domain.summary.json"
    assert f.exists(), f"pass --injected_side or keep {f.name} (build_domain.py) next to the case file"
    return json.loads(f.read_text())["injected_side"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    for k in ("pred", "priors", "cta", "dsa_raw", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--injected_side", choices=("R", "L"), default=None)
    ap.add_argument("--n_artery", type=int, default=None)
    a = ap.parse_args()
    case, pts, seed, z, att, ts = C.load(a.case, a.pred, a.n_artery)
    pid = case.pid
    inj = injected_side(case, a.injected_side)
    seg_img = nib.load(case.file("semantic_labels"))
    mid, signs = C.midline(seg_img)
    terr, info, veins = C.territories(nib.load(a.cta), seg_img, inj, mid, signs[1 if inj == "R" else 2])
    views = C.dsa_views(case, z)
    lat = C.lateral_run(views, pts)
    name = {lat: "lat", ("b" if lat == "a" else "a"): "pa"}
    res = dict(pid=pid, injected_side=inj, midline_x=mid, lateral_run=lat, views={})

    bp = C.backprojection(pts, views)
    start, end = (float(x) for x in np.nanpercentile(bp, [Q_LO, Q_HI]))
    res["clock"] = dict(start_s=start, end_s=end)
    sc = C.seed_curves(pts.astype(np.float32), seed, views)
    D, dinfo = OF.bolus_width(sc)
    g_in, c_in, iinfo = OF.inlet(sc)
    res.update(floodfill_outflow_D_s=D, bolus_width=dinfo, physics_inlet=iinfo)

    pr = np.load(a.priors)
    assert np.allclose(pr["points"], pts, atol=1e-3), "prior voxels differ from the NCA artery domain"
    tv = {}
    for m in PRIORS:
        x = pr[m].astype(np.float64)
        lo, hi = np.nanpercentile(x, [Q_LO, Q_HI])
        tv[m] = np.where(np.isfinite(x), start + (x - lo) / (hi - lo) * (end - start), np.inf)
    tv["backproj_step"] = np.where(np.isfinite(bp), bp, np.inf)

    for run in ("a", "b"):
        v = name[run]
        cam = views[run]["cam"]
        dsa = C.raw_view(case, a.dsa_raw, pid, run)
        reg = C.regions(terr, info, cam, dsa["text"], pts)
        amask = C.run_npz(case, run)["artery"].astype(bool)
        dom = C.footprint(pts, cam, DOM_DIL)
        vf = C.footprint(veins, cam, VEIN_DIL)
        A = amask & dom & ~vf & ~dsa["text"]
        core = binary_dilation(amask | dom, iterations=RING_IN)
        ring = binary_dilation(amask | dom, iterations=RING_OUT) & ~core & ~vf & ~dsa["text"]
        den = uniform_filter(ring.astype(np.float32), BOX)
        bg = np.stack([uniform_filter(f * ring, BOX) for f in dsa["lin"]]) / np.maximum(den, 1e-6)[None]
        fb = np.array([np.median(f[ring]) if ring.any() else 0.0 for f in dsa["lin"]])
        bg = np.where((den > 0.02)[None], bg, fb[:, None, None])
        img = dsa["lin"] - bg
        regs = dict(tot=A & reg["tot"], mca=A & reg["mca"])
        t = dsa["t"]
        ri, ci, ok = C.pixels(pts, cam)
        w = C.cone_weight(pts, cam)
        inr = {}
        for k, r in regs.items():
            inr[k] = np.zeros(len(w), bool)
            inr[k][ok] = r[ri[ok], ci[ok]]
        curves = {"backproj_step": (t[:, None] >= tv["backproj_step"][None, :]).astype(np.float32)}
        sf = tv["floodfill"]
        curves["floodfill"] = ((t[:, None] >= sf[None, :]) & (t[:, None] < (sf + D)[None, :])).astype(np.float32)
        for m in ("simplephys", "poiseuille"):
            sr = np.where(np.isfinite(tv[m]), np.maximum(tv[m] - start, 0.0), np.nan)
            curves[m] = OF.physics_on(sr, g_in, c_in, t - start, tmax_ext=4 * (t[-1] - start) + 10).astype(np.float32)
        curves["nca"] = C.interp_frames(att, ts, t)
        res["views"][v] = dict(run=run, t=t.tolist(), prepended=dsa["prepended"], onset=dsa["onset"],
                               art_px=dict(A=int(A.sum()), **{k: int(r.sum()) for k, r in regs.items()}),
                               dsa={k: img[:, r].sum(1).tolist() for k, r in regs.items()},
                               models={m: {k: (Cm[:, inr[k]] * w[inr[k]][None]).sum(1).tolist() for k in regs}
                                       for m, Cm in curves.items()})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C.write_json(out / f"{pid}.json", res)
    print(pid, json.dumps(dict(side=inj, lateral_run=lat, clock=res["clock"], D_s=D,
                               art_px={v: res["views"][v]["art_px"] for v in ("pa", "lat")})), flush=True)


if __name__ == "__main__":
    main()
