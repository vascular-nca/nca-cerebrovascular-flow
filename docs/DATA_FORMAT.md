# Data format

Everything the trainers read is described by one small JSON file per patient (`<pid>_case.json`, see `nca_vessel/case.py`).
The data-preparation scripts in `experiments/isles/prep` and `experiments/tair/prep` write all files below; to use your own data,
write them in the same format.

## Coordinates

- **World frame (mm):** `world = A[:3, :3] @ (ijk - (shape - 1) / 2)` for a NIfTI volume with affine `A`. The translation column
  is ignored, so the volume center is the origin; z points superior.
- **Domain grid:** a regular 0.5 mm grid given by `grid_lo`, `grid_hi`, `grid_step`. Cell `i, j, k` sits at
  `grid_lo + (i, j, k) * grid_step`. Cells are addressed by their flat (C-order) index, `domain_idx`.
- **Detector:** 512 x 512 pixels. A camera is a `(4, 3)` array `(source, t00, du, dv)`:
  - `source`: the x-ray source;
  - `t00`: the world position of pixel (0, 0);
  - `du`, `dv`: the world steps of one pixel along columns and rows.

  `nca_vessel.geometry.project` maps world points to (row, col, depth).

## Domain file (`*_artery_domain.npz`, `*_vein_domain.npz`)

| key | shape / type | meaning |
|---|---|---|
| `domain_idx` | (n,) int32 | flat grid indices of the vessel cells (sorted) |
| `sdist` | (n,) float16 | signed distance to the brain surface (mm, positive inside) |
| `cams` | (2, 4, 3) float | cameras of view 0 (lateral) and view 1 (posteroanterior) |
| `runs` | (2,) str | DSA run name of each view (file `<dsa_dir>/<run>.npz`) |
| `carotid_root` | (3,) float | seed point (mm); the NCA is seeded at domain cells within 3 mm |
| `carotid_side` | int | label of the injected carotid in the carotid segmentation |
| `grid_lo`, `grid_hi`, `grid_step` | | the grid |
| `reg_loss` | (2,) float | registration loss per view (informational) |

`*_artery_bridges.npz` holds the tube-bridge cells added to close gaps in the segmentation:
- `world_mm` (m, 3): cell positions;
- `flat_idx`: grid indices;
- `label`: the class of the piece each bridge joins.

Bridge cells are always treated as artery.

## Labels

A domain cell's compartment comes from one of three sources:
- `labels`: a NIfTI on the scan grid, 1 = artery, 2 = vein;
- `labels_from_semantic: true`: derived from `semantic_labels`, vein = `vein_label` (default 22), artery = every other non-zero class;
- neither given: every cell is artery (TOF-MRA).

The vein stage also reads `semantic_labels` for the distal-artery classes that feed the tissue (default: SemanticVessel classes
5, 6, 9, 10, 17, 18, 21) and for the vein radius.

## DSA run (`<dsa_dir>/<run>.npz`)

| key | shape / type | meaning |
|---|---|---|
| `darkness` | (T, 512, 512) float16 | `(baseline - intensity) / scale`, clipped to [0, 1]; burned-in text zeroed |
| `artery` | (512, 512) bool | DSA artery mask (union over contrast frames) |
| `icamask` | (512, 512) bool | injected ICA trunk |
| `arrival` | (512, 512) float32 | half-maximum arrival (frames after the baseline frame), NaN off-artery |
| `onset_idx` | int | first contrast frame (>= 1); frame `onset_idx - 1` is the baseline |
| `n_frames`, `native_h`, `precontrast` | | |
| `times_s` | (T,) float, optional | frame times in seconds; without it, frames are 0.5 s apart |
| `art_range_frames` | (2,) int, optional | first and last arterial-phase frame (used with `arterial_phase_only`) |

The images must already be in the detector orientation of the cameras.

## Outputs

`python -m nca_vessel.train_artery case.json --out d` writes three files:
- `<pid>_artery_pred.npz`: `att_steps` (attenuation at every saved NCA step), `step`, `time_s`, the per-view frame steps `idx_a` and
  `idx_b`, and the domain keys;
- `<pid>_artery.pt`: weights and per-view gain `log_k`;
- `<pid>_artery.json`: training log and loss.

`python -m nca_vessel.train_vein case.json --out d` adds three more:
- `<pid>_vein_pred.npz`;
- `<pid>_stitch_pred.npz`: arteries + veins at the DSA frames, with the stitched renderings `lat` and `pa`;
- `<pid>_stitch_smooth_pred.npz`: the stitched rollout every 1/16 s, with `att`, `time_s`, `domain_idx` and `n_artery`. The first
  `n_artery` columns are the arterial domain in training order.
