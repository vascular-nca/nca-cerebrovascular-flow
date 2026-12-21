# docs

The project page, served with GitHub Pages: <https://vascular-nca.github.io/nca-cerebrovascular-flow/>

- `index.html`, `style.css`, `viewer.js`: the page and its three.js viewer (`vendor/`)
- `data/`: one folder per patient, written by [`tools/export_web.py`](../tools/export_web.py)
- [`DATA_FORMAT.md`](DATA_FORMAT.md): the input files the trainers read, for running on your own data

The DSA images in `data/` are downsampled previews for display only and are not suitable for research use.
