# Modeling cerebrovascular flow using neural cellular automata

Anonymous code release for a paper under double-blind review.
Interactive project page: <https://vascular-nca.github.io/nca-cerebrovascular-flow/> (source in `docs/`).

<p align="center">
  <img src="assets/isles_p1.gif" width="49%" alt="ISLES'24 patient 1: arteries and veins">
  <img src="assets/tair_00024.gif" width="49%" alt="TAIR patient 00024: arteries">
</p>
<p align="center"><sub>Fitted NCA rollouts, filled vessels only, turning about the vertical axis as the contrast fills. Left: ISLES'24 patient 1
(CTA vessel domain), arteries (red) then veins (blue). Right: TAIR patient 00024 (TOF-MRA vessel domain), arteries only.</sub></p>

Given a 3D vessel segmentation (CTA or TOF-MRA) and a registered biplane digital subtraction angiogram (DSA), a 3D neural cellular
automaton (NCA) grows the contrast through the vessel tree from the injected carotid. It is fitted so that its projections reproduce
the DSA frames. Contrast can reach a voxel only through a connected vessel path from the seed. The result is a 4D (3D + time)
contrast-flow estimate that is consistent with both views.

- **Arterial stage:** an NCA on the arterial domain, K = 128 steps per 0.5 s of real time, rendered with a noisy-or projector and a
  per-view gain.
- **Venous stage (CTA only):** a tissue-fed NCA on the veins, driven by the arterial solution.
- **Stitching:** both stages are combined into one rollout.

## Install

```bash
conda create -n nca-vessel python=3.10 && conda activate nca-vessel
pip install -r requirements.txt     # install the CUDA build of torch for your system first
```

A GPU with 24 GB or more is recommended for training. Data preparation, evaluation and the baselines run on the CPU.

## Repository layout

| path | contents |
|---|---|
| `nca_vessel/` | the model and trainers: `train_artery.py`, `train_vein.py` (venous stage + stitch); `case.py` (inputs), `projector.py`, `geometry.py`, `metrics.py` |
| `baselines/` | the geometry-only baselines (flood fill, transit physics, network physics) and their DSA-driven washout |
| `experiments/isles/` | ISLES'24 (CTA): `prep/`, `eval/` (Table: agreement with DSA), `baselines/` (Fig.: arterial contrast over time) |
| `experiments/tair/` | TAIR (TOF-MRA): `prep/`, `eval/` (Table: agreement with DSA), `pairing_corrections.json` |
| `tools/` | rollouts at fine time steps, GIF rendering, project-page export |
| `docs/` | project page (static, three.js) and [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) |

## Running on your own data

Write the files described in [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) and a `case.json`, then train:

```bash
python -m nca_vessel.train_artery case.json --out runs/<pid> [--wandb_project nca-vessel]
python -m nca_vessel.train_vein   case.json --out runs/<pid>      # needs veins (CTA); skip for arterial-only data
```

## TAIR (TOF-MRA, public data)

The TAIR images are public ([dataset documentation](https://kitware.github.io/TAIR/),
[AWS Open Data](https://registry.opendata.aws/arpa-h-air/)). Vessel labels are the union of
[COSTA](https://github.com/iMED-Lab/COSTA) and [TopBrain](https://topbrain2025.grand-challenge.org/) predictions on the TOF-MRA.
The MRA-to-DSA registration was computed with GeoPose (arXiv:2608.16600). `examples/tair/` holds the vessel segmentations and
registration files for three patients (00024, 00097, 00141); with the public TAIR images they reproduce the paper's inputs exactly
(see [`experiments/tair/README.md`](experiments/tair/README.md)). For each patient:

```bash
cd experiments/tair/prep
EX=../../../examples/tair
python merge_segs.py <pid> --tair <TAIR root> --segs $EX/segmentations --out work/segs
python build_dsa_dataset.py <pid> --tair <TAIR root> --reg $EX/registration --out work/dsa --corrections ../pairing_corrections.json
python build_domain.py <pid> --tair <TAIR root> --segs $EX/segmentations --merged work/segs --reg $EX/registration \
    --dsa_dir work/dsa/<pid> --out work/<pid>
cd ../../..
python -m nca_vessel.train_artery experiments/tair/prep/work/<pid>/<pid>_case.json --out runs/<pid>
python experiments/tair/eval/score.py experiments/tair/prep/work/<pid>/<pid>_case.json --run runs/<pid>/<pid>_artery --out scores_tair
python experiments/tair/eval/table.py scores_tair
```

## ISLES'24 (CTA)

The [ISLES'24](https://isles-24.grand-challenge.org/) CTA images are public. The matching DSA images came from a collaborator and
cannot be redistributed, so the full pipeline is released but the data are not. Vessel labels come from the
[SemanticVessel](https://github.com/alceballosa/robust-vessel-segmentation) CTA model (classes 1-21 arteries, 22 veins).

```bash
P=experiments/isles/prep
python $P/make_registration.py <pid> --geopose_dir <poses> --pairing <refined poses json> --run_meta_dir <DSA run metadata> --out <work>/<pid>/registration.json
python $P/build_dsa_dataset.py <pid> --dsa_dir <DSA frames> --seg_dir <DSA labels> --out <work>/dsa [--onsets f --frame_times f]
python $P/build_dsa_dataset.py <pid> --dsa_dir <DSA frames> --seg_dir <DSA labels> --out <work>/dsa_raw_onset --no_onset_fix
python $P/build_domain.py <pid> --semantic <seg> --carotid <carotid seg> --cta <CTA> --registration <work>/<pid>/registration.json \
    --dsa_dir <work>/dsa/<pid> --lit_dsa_dir <work>/dsa_raw_onset/<pid> --out <work>/<pid>
python -m nca_vessel.train_artery <work>/<pid>/<pid>_case.json --out runs/<pid>
python -m nca_vessel.train_vein   <work>/<pid>/<pid>_case.json --out runs/<pid>
```

`--onsets` and `--frame_times` give runs a and b one shared onset and their DICOM frame times; the paper used them wherever frame times
were available. `--lit_dsa_dir` reproduces the paper's bridge test, which ran on the runs before the onset fixes.

**Agreement with the DSA (Table):**

```bash
python experiments/isles/eval/score.py <case.json> --pred runs/<pid>/<pid>_stitch_pred.npz --out scores_isles
python experiments/isles/eval/table.py scores_isles
```

**Baselines (Fig.: arterial contrast over time):**

```bash
B=experiments/isles/baselines
python $B/priors.py <case.json> --pred runs/<pid>/<pid>_stitch_smooth_pred.npz --out baselines_out/priors
python $B/curves.py <case.json> --pred runs/<pid>/<pid>_stitch_smooth_pred.npz --priors baselines_out/priors/<pid>_prior_arrival.npz \
    --cta <CTA> --dsa_raw <DSA frames> --out baselines_out/curves
python $B/pool.py baselines_out/curves --out baselines_out/pool     # shape errors, Wilcoxon tests, figure
```

## Reproducibility

The released code was checked against the code that produced the paper. Every comparison below used the original inputs.
- **Data preparation:** all rebuilt arrays are identical (DSA datasets, domains, bridges, brain distance, merged MRA labels).
- **Training:** the original checkpoints are reproduced.
- **Evaluation:** both tables are identical to the paper.
- **Baselines:** the baseline arrivals are identical; the per-patient curves agree to 1e-7, and the pooled statistics behind the figure match the paper exactly.

One known difference: 10 of about 2,600 per-pixel timing lags differ by one 0.05 s grid step. Lags are not reported in the paper.

## License

Code: MIT ([`LICENSE`](LICENSE)). three.js (`docs/vendor/`) is MIT licensed (`docs/vendor/LICENSE.three.txt`). The TAIR images
are distributed by the TAIR project under its own terms.
