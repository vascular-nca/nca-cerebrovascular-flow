# tools

Helpers for figures and the project page. None are needed to train or evaluate.

| file | contents |
|---|---|
| `rollout_artery.py` | rolls a trained arterial NCA forward and saves its 3D contrast at fine time steps |
| `render_rollout.py` | renders a rollout as a GIF (two views, or one rotating view with `--rotate`) |
| `vessel_cells.py` | rasterizes a whole vessel segmentation onto a rollout's grid (the page's "whole brain" toggle) |
| `export_web.py` | exports a rollout, and optionally DSA previews, for the project page |
