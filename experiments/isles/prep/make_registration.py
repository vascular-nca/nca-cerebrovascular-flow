"""Collect the 2D/3D registration of one ISLES'24 patient into registration.json (the input format of build_domain.py).

Our ISLES'24 runs were registered with GeoPose (test-time-optimized poses, one per DSA view and treatment phase). This script reads
  --geopose_dir   <dir>/<case>/metrics.json   GeoPose output: scores[<last iteration>][<phase>][<view>] with rotation_rad, translation_mm
  --pairing       <pid>.json                  per view (pre_lat, pre_pa, post_lat, post_pa): DSA run letter ("run"), injected carotid
                                              label of the carotid segmentation ("side"), registration loss ("loss_after")
  --run_meta_dir  <dir>/<pid>_<run>.json      per DSA run: d_source_to_detector (mm)
and writes registration.json:
  {"runs": [run per view], "views": [{"rotation": [3], "translation": [3], "sdd": mm} or null, ...], "carotid_label": 1|2,
   "reg_loss": [4]}
View order: pre lateral, pre PA, post lateral, post PA (only the first two are used for training).
Usage: make_registration.py <pid> --geopose_dir ... --pairing ... --run_meta_dir ... --out registration.json
"""
import argparse
import json
from pathlib import Path

ORDER = [("pre", "lat"), ("pre", "pa"), ("post", "lat"), ("post", "pa")]
RUN_OF = {("pre", "lat"): "a", ("pre", "pa"): "b", ("post", "lat"): "c", ("post", "pa"): "d"}


def geopose_poses(geopose_dir, pid):
    for d in Path(geopose_dir).iterdir():
        m = json.loads((d / "metrics.json").read_text())
        if m["patient_id"] != pid:
            continue
        sc = m["scores"][str(max(int(b) for b in m["scores"]))]
        return {(ts, v): dict(rotation=e["rotation_rad"][0], translation=e["translation_mm"][0]) for ts, views in sc.items() for v, e in views.items()}
    raise FileNotFoundError(f"no GeoPose result for {pid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    ap.add_argument("--geopose_dir", required=True); ap.add_argument("--pairing", required=True); ap.add_argument("--run_meta_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    poses = geopose_poses(a.geopose_dir, a.pid)
    pairing = json.loads(Path(a.pairing).read_text())
    runs, views, loss = [], [], []
    for ts, v in ORDER:
        info = pairing.get(f"{ts}_{v}")
        if info is None:
            runs.append(""); views.append(None); loss.append(None); continue
        run = info["run"]
        assert run == RUN_OF[(ts, v)], f"{a.pid} {ts} {v}: paired run {run}, expected {RUN_OF[(ts, v)]}"
        runs.append(run); loss.append(info["loss_after"])
        if (ts, v) not in poses:
            views.append(None); continue
        sdd = float(json.loads((Path(a.run_meta_dir) / f"{a.pid}_{run}.json").read_text())["d_source_to_detector"])
        views.append(dict(poses[(ts, v)], sdd=sdd))
    out = dict(pid=a.pid, runs=runs, views=views, carotid_label=int(pairing["pre_lat"]["side"]), reg_loss=loss)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
