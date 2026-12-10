"""Render a 3D NCA rollout as an animated GIF: lateral and PA views side by side (default), or with --rotate one view of the filled
vessels only, turning about the head's vertical axis while the contrast fills (black background, the project page's dark colors).

Surfaces: per compartment (artery, vein) the domain voxels are blurred (sigma 0.7 voxel), contoured at 0.3 (marching cubes) and
Taubin-smoothed. Each surface vertex takes the contrast of its nearest voxel. Coloring: per-compartment scale = 95th percentile of
contrast > 0.02 over the whole rollout; a vertex is lit when contrast / scale > 0.08, colored gray -> red (artery) or blue (vein) with
weight 0.6 + 0.4 * contrast / scale; unlit vessels are a light gray ghost (with --rotate they are left out: a triangle is drawn when any
of its corners is lit). Views look along each camera's detector normal (parallel
projection) with the detector's orientation, so they match the DSA images.
Needs pyvista (offscreen rendering). Writes <out>/<name>.gif and <out>/<name>_frames/<view>_<k>.png (rot_<k>.png with --rotate).
Usage: render_rollout.py <smooth_pred.npz> --domain <artery domain npz (cameras)> --out d --name n [--n_artery N] [--every 2] [--fps 12]
       [--rotate [--turns 1] [--size 560x460]]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ART, VEIN, GHOST = np.array([0.698, 0.094, 0.169]), np.array([0.129, 0.400, 0.675]), np.array([0.70, 0.70, 0.70])
ART_DARK, VEIN_DARK, GHOST_DARK = np.array([0.93, 0.25, 0.30]), np.array([0.30, 0.60, 1.00]), np.array([0.55, 0.55, 0.58])   # page, dark theme
LIT, HPX = 0.08, 520


def surfaces(pts, groups, step):
    lo = pts.min(0) - 3.0
    dims = np.ceil((pts.max(0) + 3.0 - lo) / step).astype(int) + 1
    out = {}
    for name, sel in groups.items():
        if not sel.any():
            continue
        occ = np.zeros(dims, np.float32)
        ijk = np.round((pts[sel] - lo) / step).astype(int)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = 1
        grid = pv.ImageData(dimensions=dims, spacing=(step,) * 3, origin=lo)
        grid.point_data["occ"] = gaussian_filter(occ, 0.7).ravel(order="F")
        m = grid.contour([0.3], scalars="occ").smooth_taubin(n_iter=30, pass_band=0.05).compute_normals(consistent_normals=True)
        idx = np.flatnonzero(sel)
        out[name] = (m, idx[cKDTree(pts[idx]).query(np.asarray(m.points))[1]])
    return out


def render_view(meshes, att, scale, cam, frames):
    U = cam[2] / np.linalg.norm(cam[2])
    V = -cam[3] / np.linalg.norm(cam[3])
    dop = np.cross(V, U)
    allp = np.concatenate([np.asarray(m.points) for m, _ in meshes.values()])
    u, v = allp @ U, allp @ V
    wu, wv = np.ptp(u) + 6.0, np.ptp(v) + 6.0
    C = (u.min() + u.max()) / 2 * U + (v.min() + v.max()) / 2 * V + float(np.median(allp @ dop)) * dop
    W = int(round(HPX * wu / wv))
    imgs = []
    for f in frames:
        pl = pv.Plotter(off_screen=True, window_size=(W, HPX), lighting="none")
        for name, base in (("vein", VEIN), ("artery", ART)):
            if name not in meshes:
                continue
            m, nn = meshes[name]
            m = m.copy()
            w = np.clip(att[f, nn] / scale[name], 0, 1)
            ww = np.where(w > LIT, 0.6 + 0.4 * w, 0.0)[:, None]
            m.point_data["rgb"] = np.round(((1 - ww) * GHOST + ww * base) * 255).astype(np.uint8)
            pl.add_mesh(m, scalars="rgb", rgb=True, smooth_shading=True, specular=0.3, specular_power=20, ambient=0.2, diffuse=0.85)
        pl.add_light(pv.Light(position=C - 600.0 * dop + 350.0 * V + 150.0 * U, focal_point=C, intensity=1.0, light_type="scene light"))
        pl.add_light(pv.Light(position=C - 600.0 * dop, focal_point=C, intensity=0.4, light_type="scene light"))
        c = pl.camera
        c.SetParallelProjection(True); c.SetFocalPoint(*C); c.SetPosition(*(C - 800.0 * dop)); c.SetViewUp(*V)
        c.SetParallelScale(wv / 2); c.SetClippingRange(1.0, 3000.0)
        pl.enable_anti_aliasing("ssaa")
        imgs.append(pl.screenshot(return_img=True))
        pl.close()
    return imgs


def rotate_about(vec, axis, ang):
    """Rodrigues rotation of vec about the unit axis by ang radians."""
    return vec * np.cos(ang) + np.cross(axis, vec) * np.sin(ang) + axis * np.dot(axis, vec) * (1 - np.cos(ang))


def render_rotating(meshes, att, scale, cam, frames, turns=1.0, size=(560, 460)):
    """--rotate: one view that starts at the lateral camera and turns `turns` times about the head's vertical (the detector's up)
    over the rollout. Only filled vessels are drawn (contrast / scale > LIT), on black, colored as on the project page's dark theme."""
    U = cam[2] / np.linalg.norm(cam[2])
    V = -cam[3] / np.linalg.norm(cam[3])
    dop0 = np.cross(V, U)
    allp = np.concatenate([np.asarray(m.points)[(att[frames][:, nn] / scale[k] > LIT).any(0)] for k, (m, nn) in meshes.items()])   # frame what is drawn
    hv = allp @ V
    C = allp.mean(0)
    C = C - (C @ V) * V + (hv.min() + hv.max()) / 2 * V                 # horizontal centroid, vertical box center
    radial = np.linalg.norm((allp - C) - np.outer((allp - C) @ V, V), axis=1)
    half_w, half_h = float(radial.max()) + 3.0, float(np.ptp(hv)) / 2 + 3.0
    W, hpx = size
    view_half_h = max(half_h, half_w * hpx / W)                          # fit the widest turn and the full height in a fixed frame
    imgs = []
    for k, f in enumerate(frames):
        dop = rotate_about(dop0, V, 2 * np.pi * turns * k / max(len(frames), 1))
        pl = pv.Plotter(off_screen=True, window_size=(W, hpx), lighting="none")
        pl.set_background("black")
        for name, base in (("vein", VEIN_DARK), ("artery", ART_DARK)):
            if name not in meshes:
                continue
            m, nn = meshes[name]
            w = np.clip(att[f, nn] / scale[name], 0, 1)
            lit = w > LIT
            if lit.sum() < 3:
                continue
            ww = (0.6 + 0.4 * w)[:, None]
            m = m.copy()
            m.point_data["rgb"] = np.round(((1 - ww) * GHOST_DARK + ww * base) * 255).astype(np.uint8)
            sub = m.extract_points(np.flatnonzero(lit), adjacent_cells=True).extract_surface()     # any lit corner: no pinholes at the front
            if sub.n_cells == 0:
                continue
            pl.add_mesh(sub, scalars="rgb", rgb=True, smooth_shading=True, specular=0.3, specular_power=20, ambient=0.2, diffuse=0.85)
        pl.add_light(pv.Light(position=(0.35, 0.55, 1.0), focal_point=(0, 0, 0), intensity=1.0, light_type="camera light"))
        pl.add_light(pv.Light(position=(0, 0, 1.0), focal_point=(0, 0, 0), intensity=0.4, light_type="camera light"))
        c = pl.camera
        c.SetParallelProjection(True); c.SetFocalPoint(*C); c.SetPosition(*(C - 800.0 * dop)); c.SetViewUp(*V)
        c.SetParallelScale(view_half_h); c.SetClippingRange(1.0, 3000.0)
        pl.enable_anti_aliasing("ssaa")
        imgs.append(pl.screenshot(return_img=True))
        pl.close()
    return imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n_artery", type=int, default=None, help="first n voxels are artery (default: npz n_artery, else all)")
    ap.add_argument("--every", type=int, default=2, help="use every k-th saved state")
    ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--title", default="")
    ap.add_argument("--rotate", action="store_true", help="one rotating view of the filled vessels only, on black")
    ap.add_argument("--turns", type=float, default=1.0, help="--rotate: full turns over the rollout")
    ap.add_argument("--size", default="560x460", help="--rotate: frame size WxH in pixels (same for every GIF)")
    a = ap.parse_args()
    z = np.load(a.pred)
    att = np.clip(z["att"].astype(np.float32), 0, None)
    lo, hi, step = z["grid_lo"], z["grid_hi"], float(z["grid_step"])
    shape = np.round((hi - lo) / step).astype(int) + 1
    pts = lo + np.stack(np.unravel_index(z["domain_idx"].astype(np.int64), shape), 1) * step
    na = a.n_artery if a.n_artery is not None else int(z["n_artery"]) if "n_artery" in z.files else len(pts)
    isa = np.arange(len(pts)) < na
    groups = dict(artery=isa, vein=~isa)
    scale = {k: float(np.percentile(att[:, s][att[:, s] > 0.02], 95)) for k, s in groups.items() if s.any() and (att[:, s] > 0.02).any()}
    meshes = {k: v for k, v in surfaces(pts, groups, step).items() if k in scale}
    cams = np.load(a.domain)["cams"]
    frames = list(range(a.every - 1, len(att), a.every))
    times = np.asarray(z["time_s"], float) if "time_s" in z.files else (np.arange(len(att)) + 1) * 0.5 / 128   # no time_s: every NCA step, K = 128 per 0.5 s
    out = Path(a.out); fd = out / f"{a.name}_frames"; fd.mkdir(parents=True, exist_ok=True)
    try:
        font, small = ImageFont.truetype("DejaVuSans.ttf", 20), ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = small = ImageFont.load_default()
    gif = []
    if a.rotate:
        imgs = render_rotating(meshes, att, scale, cams[0], frames, turns=a.turns, size=tuple(int(v) for v in a.size.split("x")))
        for k, f in enumerate(frames):
            im = Image.fromarray(imgs[k])
            im.save(fd / f"rot_{k:03d}.png")
            d = ImageDraw.Draw(im)
            d.text((12, 10), f"t = {times[f]:.2f} s", fill=(150, 150, 150), font=small)       # the README caption names the patient
            gif.append(im.convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=128))
    views = [] if a.rotate else [render_view(meshes, att, scale, cams[i], frames) for i in (0, 1)]
    for k, f in enumerate(frames if not a.rotate else []):
        L, P = Image.fromarray(views[0][k]), Image.fromarray(views[1][k])
        L.save(fd / f"lat_{k:03d}.png"); P.save(fd / f"pa_{k:03d}.png")
        canvas = Image.new("RGB", (L.width + P.width + 30, HPX + 40), "white")
        canvas.paste(L, (10, 36)); canvas.paste(P, (L.width + 20, 36))
        d = ImageDraw.Draw(canvas)
        d.text((14, 8), f"{a.title}   t = {times[f]:.2f} s".strip(), fill="black", font=font)
        d.text((10 + L.width - 80, 40), "lateral", fill=(90, 90, 90), font=font)
        d.text((20 + L.width + P.width - 40, 40), "PA", fill=(90, 90, 90), font=font)
        gif.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=128))
    gif[0].save(out / f"{a.name}.gif", save_all=True, append_images=gif[1:] + [gif[-1]] * int(a.fps), duration=int(1000 / a.fps), loop=0,
                optimize=True)
    (out / f"{a.name}.json").write_text(json.dumps(dict(pred=str(a.pred), frames=len(frames), n=int(len(pts)), n_artery=int(na), scale=scale)))
    print(f"{a.name}: {len(frames)} frames -> {out / (a.name + '.gif')} ({(out / (a.name + '.gif')).stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
