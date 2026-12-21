# nca_vessel

The model, the two trainers and the shared geometry. Everything here works on one patient described by a `case.json`
(format: [`case.py`](case.py) and [`../docs/DATA_FORMAT.md`](../docs/DATA_FORMAT.md)).

| file | contents |
|---|---|
| `train_artery.py` | stage 1: fits the arterial NCA to the biplane DSA |
| `train_vein.py` | stage 2 (CTA only): tissue-fed venous NCA, then the stitched artery + vein rollout |
| `model.py` | the NCA update step, the connectivity gate, the tissue compartment |
| `projector.py` | differentiable cone-beam projection of the 3D contrast onto each DSA view |
| `case.py` | loads a case: domains, labels, DSA runs, loss weights |
| `domain.py`, `bridges.py`, `sampling.py`, `brain.py` | building the 0.5 mm vessel domain: injected side, tube bridges, brain distance |
| `geometry.py` | world grid and camera conventions |
| `dsa.py` | DSA dataset format and arrival-time helpers |
| `metrics.py` | the paper's agreement metrics (Dice, clDice, NCC, curve correlation) |

```bash
python -m nca_vessel.train_artery case.json --out runs/<pid> [--wandb_project nca-vessel]
python -m nca_vessel.train_vein   case.json --out runs/<pid>      # CTA cases with veins only
```
