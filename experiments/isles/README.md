# ISLES'24 (CTA + biplane DSA)

Arterial and venous NCA on the ISLES'24 CTA. The CTA images are public; the matching DSA is not released, so these scripts document
and reproduce the pipeline but cannot run without that data.

| folder | scripts | output |
|---|---|---|
| `prep/` | `make_registration.py`, `build_dsa_dataset.py`, `build_domain.py` | registration, 512 px DSA runs, vessel domains and `case.json` |
| `eval/` | `score.py`, `table.py` | agreement with the DSA (paper table) |
| `baselines/` | `priors.py`, `curves.py`, `pool.py` | arterial contrast over time, NCA vs the geometry-only baselines (paper figure) |

The full command sequence is in the [main README](../../README.md#isles24-cta). Each script's header lists its inputs and outputs.
