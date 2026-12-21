# TAIR example inputs

Vessel segmentations and MRA-to-DSA registration for three TAIR patients (00024, 00097, 00141). Together with the public TAIR images
they reproduce the paper's inputs for these patients.

- `segmentations/{costa,topbrain}/<pid>.nii.gz`: MRA vessel segmentations (COSTA and TopBrain predictions, native MRA grid)
- `registration/`: GeoPose poses, DSA crops and frames, DSA vessel labels and brain masks

How to run them, and what each registration file holds: [`experiments/tair/README.md`](../../experiments/tair/README.md).
