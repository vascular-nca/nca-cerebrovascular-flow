"""Cohort scoring and figure for the baseline comparison (curves.py outputs).

Shape error per patient, view and region: sum_t (y - g x)^2 / sum_t y^2 over every DSA frame after the baseline frame (t > 0), y = DSA
curve, x = model curve, g = least-squares gain (so only the shape is compared). Regions: shape_pa_tot (all arteries, PA), shape_lat_tot
(all arteries, lateral), shape_pa_mca (MCA territory, PA). Summary = median (interquartile range); NCA vs each method: two-sided
Wilcoxon signed-rank test over patients scored by both, and the number of patients where the NCA error is lower.
Figure (paper): per patient the DSA is scaled to its own peak and each model by its gain, interpolated onto 0-10 s (no extrapolation),
then the median across patients (shown where >= max(5, 25%) of the patients contribute).
Writes <out>/{per_patient.csv, summary.md, summary.json, cohort_curves.{pdf,png,svg}}.
Usage: pool.py <curves dir> --out <dir> [--patients list.txt]
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METHODS = ["nca", "floodfill", "simplephys", "poiseuille", "backproj_step"]
METRICS = [("shape_pa_tot", "pa", "tot"), ("shape_lat_tot", "lat", "tot"), ("shape_pa_mca", "pa", "mca")]
LABEL = dict(dsa="DSA (ref.)", nca="NCA", floodfill="Flood fill", simplephys="Transit physics", poiseuille="Network physics",
             backproj_step="DSA back-projection (reference)")
COLOR = dict(dsa="#4d4d4d", nca="#2e6f6b", floodfill="#c2493d", simplephys="#e08a2e", poiseuille="#d98ca5")
MIN_PX = 20                      # a region with fewer arterial pixels is left out of the figure
GRID_S = np.arange(0.0, 10.01, 0.25)


def shape_errors(r):
    out = {}
    for m in METHODS:
        d = {}
        for key, v, k in METRICS:
            V = r["views"][v]
            sel = np.array(V["t"]) > 0
            y, x = np.array(V["dsa"][k])[sel], np.array(V["models"][m][k])[sel]
            if sel.sum() < 3 or (y ** 2).sum() <= 0:
                continue
            g = (x @ y) / max(x @ x, 1e-12)
            d[key] = float(((y - g * x) ** 2).sum() / (y ** 2).sum())
        out[m] = d
    return out


def interp(x, t, g):
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.full(len(g), np.nan)
    y = np.interp(g, t[ok], x[ok])
    y[(g < t[ok].min()) | (g > t[ok].max())] = np.nan
    return y


def collect(results):
    panels = {key: {m: [] for m in ["dsa"] + METHODS} for key, _, _ in METRICS}
    for r in results:
        for key, v, k in METRICS:
            V = r["views"][v]
            t = np.array(V["t"])
            y = np.array(V["dsa"][k])
            sel = t > 0
            if y.max() <= 0 or V["art_px"][k] < MIN_PX:
                continue
            pk = y.max()
            panels[key]["dsa"].append(interp(y / pk, t, GRID_S))
            for m in METHODS:
                x = np.array(V["models"][m][k])
                gain = (x[sel] @ y[sel]) / max(x[sel] @ x[sel], 1e-12)
                panels[key][m].append(interp(gain * x / pk, t, GRID_S))
    return panels


def median_curve(Y):
    Y = np.array(Y)
    n = np.isfinite(Y).sum(0)
    keep = n >= max(5, int(0.25 * len(Y)))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.where(keep, np.nanmedian(Y, 0), np.nan)


def figure(panels, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import offset_copy
    ink, bg = "#000000", "#eeeeee"
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 7, "axes.edgecolor": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out",
                         "ytick.direction": "out", "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(7.2, 2.45), facecolor=bg)
    gs = fig.add_gridspec(1, 3, wspace=0.14, left=0.075, right=0.86, top=0.85, bottom=0.18)
    axA = fig.add_subplot(gs[0])
    axes = [axA, fig.add_subplot(gs[1], sharey=axA), fig.add_subplot(gs[2], sharey=axA)]
    fig.add_artist(matplotlib.lines.Line2D([0.873, 0.873], [0.06, 0.94], transform=fig.transFigure, color="white", lw=1.5))
    titles = dict(shape_pa_tot="All arteries (PA)", shape_lat_tot="All arteries (LAT)", shape_pa_mca="MCA only (PA)")
    handles = {}
    for a, (key, _, _), letter in zip(axes, METRICS, "ABC"):
        a.set_facecolor(bg)
        a.set_xlim(0, 10)
        a.set_xticks([0, 2, 4, 6, 8, 10])
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.text(0, 1, letter, transform=offset_copy(a.transAxes, fig=fig, x=-6, y=13, units="points"), fontsize=9, fontweight="bold",
               ha="right", va="bottom")
        a.text(0.5, 1, titles[key], transform=offset_copy(a.transAxes, fig=fig, y=5, units="points"), ha="center", va="bottom")
        for m in ["poiseuille", "simplephys", "floodfill", "nca", "dsa"]:          # DSA and NCA on top
            if not len(panels[key][m]):
                continue
            ls = (0, (4, 2)) if m == "dsa" else "-"
            (handles[m],) = a.plot(GRID_S, median_curve(panels[key][m]), color=COLOR[m], lw=0.85, ls=ls, solid_capstyle="butt")
    for a in axes[1:]:
        a.tick_params(axis="y", labelleft=False)
    axA.set_ylim(0, 1.0)
    axA.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axA.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    axA.set_ylabel("Arterial contrast (fraction of DSA peak)", labelpad=4)
    fig.text((0.075 + 0.86) / 2, 0.03, "Time after baseline frame (s)", ha="center", va="bottom")
    order = ["dsa", "nca", "floodfill", "simplephys", "poiseuille"]
    fig.legend([handles[m] for m in order], [LABEL[m] for m in order], loc="center left", ncol=1, frameon=False, bbox_to_anchor=(0.879, 0.5),
               borderaxespad=0, handlelength=1.6, handletextpad=0.6, labelspacing=0.8, fontsize=7)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"cohort_curves.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("curves")
    ap.add_argument("--out", required=True)
    ap.add_argument("--patients", default=None)
    a = ap.parse_args()
    src = Path(a.curves)
    pids = Path(a.patients).read_text().split() if a.patients else sorted(f.stem for f in src.glob("*.json"))
    missing = [p for p in pids if not (src / f"{p}.json").exists()]
    results = [json.loads((src / f"{p}.json").read_text()) for p in pids if p not in missing]
    rows = [dict(pid=r["pid"], method=m, **{k: d.get(k, np.nan) for k, _, _ in METRICS}) for r in results for m, d in shape_errors(r).items()]
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_patient.csv", index=False)
    summ = {}
    lines = [f"# Arterial contrast-curve shape error, {df.pid.nunique()} patients (missing: {missing})", "",
             "| metric | " + " | ".join(LABEL[m] for m in METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
    for k, _, _ in METRICS:
        cells, entry = [], {}
        for m in METHODS:
            x = df[df.method == m][k].dropna()
            med, q1, q3 = (np.median(x), np.percentile(x, 25), np.percentile(x, 75)) if len(x) else (np.nan,) * 3
            entry[m] = dict(n=int(len(x)), median=float(med), q1=float(q1), q3=float(q3))
            cell = f"{med:.3f} ({q1:.3f}-{q3:.3f})"
            if m != "nca":
                w = df[df.method.isin(["nca", m])].pivot(index="pid", columns="method", values=k).dropna()
                if len(w) >= 5:
                    p = float(wilcoxon(w["nca"], w[m]).pvalue)
                    better = int((w["nca"] < w[m]).sum())
                    entry[m].update(p_vs_nca=p, nca_better=better, n_pairs=int(len(w)))
                    cell += f"; NCA better {better}/{len(w)}, p={p:.2g}"
            cells.append(cell)
        summ[k] = entry
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", "Median (interquartile range); lower is better. p = two-sided Wilcoxon signed-rank test, NCA vs method.",
              "Back-projection is a DSA-derived reference (not shown in the paper figure)."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    figure(collect(results), out)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
