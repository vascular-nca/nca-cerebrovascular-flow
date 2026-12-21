# baselines

The three geometry-only baselines of the paper. None of them reads a DSA image to place the contrast; the DSA only sets their clock
and washout.

| file | contents |
|---|---|
| `priors.py` | arrival times: flood fill (path length), transit physics (sum of length / radius), network physics (pressure solve) |
| `outflow.py` | inflow and washout driven by the measured carotid DSA curve |

These are library functions. To run them on a patient, use [`../experiments/isles/baselines/`](../experiments/isles/baselines).
