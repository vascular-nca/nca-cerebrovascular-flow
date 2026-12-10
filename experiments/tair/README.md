# TAIR (TOF-MRA + biplane DSA)

Arterial-only NCA on the TAIR Multimodal Imaging Dataset for Cerebrovascular Disease: TOF-MRA for the vessel tree, a coupled biplane
carotid DSA run for the timing.

## Inputs

| input | where | used by |
|---|---|---|
| TOF-MRA `<pid>/SCANS/MRA-H_defaced.nii.gz` and DSA videos `<pid>/FLUORO/...` | public TAIR data ([documentation](https://kitware.github.io/TAIR/), [AWS Open Data](https://registry.opendata.aws/arpa-h-air/)) | all steps |
| MRA vessel segmentations `segmentations/{costa,topbrain}/<pid>.nii.gz` | `examples/tair/` (3 patients); predictions of [COSTA](https://github.com/iMED-Lab/COSTA) and [TopBrain](https://topbrain2025.grand-challenge.org/) models on the native MRA | `merge_segs.py`, `build_domain.py` |
| registration `registration/` | `examples/tair/` (3 patients); GeoPose (arXiv:2608.16600) with test-time optimization | `build_dsa_dataset.py`, `build_domain.py` |
| pairing corrections | `pairing_corrections.json` | `build_dsa_dataset.py` |

`examples/tair/registration/` holds, for patients 00024, 00097 and 00141:
- `transforms/poses.json`: per patient, the biplane pair, the injected side, and per view the 4x4 pose of the native MRA
  (`M_tto_native`), the DSA crop and the video frame range;
- `pairs.csv`: registration errors;
- `dsa/segmentation_runs.csv`: per run, the crop, the de-duplicated frame indices and the arterial range;
- `dsa/segmentation/<tag>_art.png`: DSA vessel labels (1 artery, 2 ICA trunk) on the arterial MIP;
- `dsa/segmentation/<tag>_frame.nii.gz`: the same labels on every DSA frame;
- `dsa/skull/<tag>_SKULL_mask.png`: valid (non-text) pixels;
- `mra/hdbet_brain_masks/<pid>_bet.nii.gz`: HD-BET brain masks.

## Run one patient

```bash
cd experiments/tair/prep
EX=../../../examples/tair
python merge_segs.py 00024 --tair <TAIR root> --segs $EX/segmentations --out work/segs
python build_dsa_dataset.py 00024 --tair <TAIR root> --reg $EX/registration --out work/dsa --corrections ../pairing_corrections.json
python build_domain.py 00024 --tair <TAIR root> --segs $EX/segmentations --merged work/segs --reg $EX/registration \
    --dsa_dir work/dsa/00024 --out work/00024
cd ../../..
python -m nca_vessel.train_artery experiments/tair/prep/work/00024/00024_case.json --out runs/00024
python experiments/tair/eval/score.py experiments/tair/prep/work/00024/00024_case.json --run runs/00024/00024_artery --out scores_tair
```

Run from `examples/tair/` with the public TAIR images, the preparation reproduces the paper's inputs for all three patients:
merged labels, DSA datasets, domains and bridges are identical.

For the bridges' DSA-lit test, the paper's domains used the DSA runs before the pairing corrections; training used the corrected
runs. To match both exactly for 00141, build a second DSA dataset without `--corrections` and pass it as
`build_domain.py --lit_dsa_dir`, keeping the corrected dataset as `--dsa_dir` (the one written to the case file). The other two
patients have no corrections, so `--lit_dsa_dir` can be left out.
