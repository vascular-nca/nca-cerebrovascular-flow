<h1 align="center">Modeling cerebrovascular flow<br>using neural cellular automata</h1>

<p align="center">
  <a href="https://vascular-nca.github.io/nca-cerebrovascular-flow/"><b>Interactive project page</b></a> &nbsp;·&nbsp;
  <a href="#install">Install</a> &nbsp;·&nbsp;
  <a href="#reproducing-the-paper">Reproducing the paper</a> &nbsp;·&nbsp;
  <a href="#repository-layout">Layout</a>
</p>

<p align="center">
  <img src="assets/isles_p1.gif" width="49%" alt="ISLES'24 patient 1: contrast filling the arteries, then the veins">
  <img src="assets/tair_00024.gif" width="49%" alt="TAIR patient 00024: contrast filling the arteries">
</p>
<p align="center"><sub><b>Left:</b> ISLES'24 patient 1 (CTA), arteries then veins. &nbsp; <b>Right:</b> TAIR patient 00024 (TOF-MRA), arteries.</sub></p>

<p align="center"><i>Anonymous release for double-blind review.</i></p>

## Overview

A 3D neural cellular automaton (NCA) grows contrast through a patient's vessel tree, segmented from CTA or TOF-MRA, starting at the
injected carotid. It is fitted so that its projections reproduce the patient's biplane digital subtraction angiogram (DSA). Contrast
reaches a voxel only through a connected vessel path, so the result is a 4D (3D + time) flow estimate consistent with both views.

- **Arterial stage:** an NCA on the arterial domain, 128 steps per 0.5 s of real time, rendered through the registered DSA cameras.
- **Venous stage (CTA only):** a tissue-fed NCA on the veins, driven by the arterial solution; both stages are stitched into one rollout.

## Install

```bash
conda create -n nca-vessel python=3.10 && conda activate nca-vessel
pip install -r requirements.txt     # install the CUDA build of torch for your system first
```

Training needs a GPU with 24 GB or more; data preparation, evaluation and the baselines run on the CPU.

## Running on your own data

Write the files described in [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) and a `case.json`, then train:

```bash
python -m nca_vessel.train_artery case.json --out runs/<pid> [--wandb_project nca-vessel]
python -m nca_vessel.train_vein   case.json --out runs/<pid>      # needs veins (CTA); skip for arterial-only data
```

## Reproducing the paper

### TAIR (TOF-MRA, public data)

The TAIR images are public ([documentation](https://kitware.github.io/TAIR/), [AWS Open Data](https://registry.opendata.aws/arpa-h-air/)).
Vessel labels are the union of [COSTA](https://github.com/iMED-Lab/COSTA) and [TopBrain](https://topbrain2025.grand-challenge.org/)
predictions; the MRA-to-DSA registration is from GeoPose (arXiv:2608.16600). [`examples/tair/`](examples/tair) holds both for three
patients (00024, 00097, 00141), which reproduce the paper's inputs exactly; see [`experiments/tair/README.md`](experiments/tair/README.md).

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

### ISLES'24 (CTA)

The [ISLES'24](https://isles-24.grand-challenge.org/) CTA images are public; the matching DSA came from a collaborator and is not
released (the project page shows downsampled previews, with permission, not suitable for research use). Vessel labels come from the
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

`--onsets` and `--frame_times` give runs a and b one shared onset and their DICOM frame times (used wherever frame times were
available). `--lit_dsa_dir` reproduces the paper's bridge test, which ran on the runs before the onset fixes.

<details>
<summary><b>Evaluation and baselines</b></summary>

Agreement with the DSA (Table):

```bash
python experiments/isles/eval/score.py <case.json> --pred runs/<pid>/<pid>_stitch_pred.npz --out scores_isles
python experiments/isles/eval/table.py scores_isles
```

Geometry-only baselines (Fig.: arterial contrast over time):

```bash
B=experiments/isles/baselines
python $B/priors.py <case.json> --pred runs/<pid>/<pid>_stitch_smooth_pred.npz --out baselines_out/priors
python $B/curves.py <case.json> --pred runs/<pid>/<pid>_stitch_smooth_pred.npz --priors baselines_out/priors/<pid>_prior_arrival.npz \
    --cta <CTA> --dsa_raw <DSA frames> --out baselines_out/curves
python $B/pool.py baselines_out/curves --out baselines_out/pool     # shape errors, Wilcoxon tests, figure
```

</details>

### Reproducibility

The released code was checked against the code that produced the paper, on the original inputs:
- **Data preparation:** all rebuilt arrays are identical (DSA datasets, domains, bridges, brain distance, merged MRA labels).
- **Training:** the original checkpoints are reproduced.
- **Evaluation:** both tables are identical to the paper.
- **Baselines:** identical arrivals; per-patient curves agree to 1e-7; the pooled statistics behind the figure match exactly.

One known difference: 10 of about 2,600 per-pixel timing lags differ by one 0.05 s grid step. Lags are not reported in the paper.

## Repository layout

| path | contents |
|---|---|
| [`nca_vessel/`](nca_vessel) | model and trainers (`train_artery.py`, `train_vein.py`), inputs (`case.py`), `projector.py`, `geometry.py`, `metrics.py` |
| [`experiments/tair/`](experiments/tair) | TAIR: `prep/`, `eval/` (Table: agreement with DSA), `pairing_corrections.json` |
| [`experiments/isles/`](experiments/isles) | ISLES'24: `prep/`, `eval/` (Table), `baselines/` (Fig.: arterial contrast over time) |
| [`examples/tair/`](examples/tair) | segmentations and registration for three TAIR patients |
| [`baselines/`](baselines) | geometry-only baselines (flood fill, transit physics, network physics) and their DSA-driven washout |
| [`tools/`](tools) | fine-step rollouts, GIF rendering, project-page export |
| [`docs/`](docs) | project page (static, three.js) and [`DATA_FORMAT.md`](docs/DATA_FORMAT.md) |

## License

Code: MIT ([`LICENSE`](LICENSE)). three.js (`docs/vendor/`) is MIT licensed. The TAIR images are distributed by the TAIR project
under its own terms.
