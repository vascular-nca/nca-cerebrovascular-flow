"""ISLES'24 cohort table (paper Table: projection agreement): Dice, Dice with 1 / 2 px tolerance, clDice, NCC (image metrics, tau 0.05)
and per-pixel curve correlation, for the model region, artery pixels and vein pixels, PA and lateral views; median (25th-75th
percentile) over patients. Reads <scores>/<pid>.json (score.py). Writes <scores>/table_isles.tex and table_isles.csv.
Usage: table.py <scores dir> [--patients file]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from nca_vessel.metrics import paper_round, summary      # noqa: E402

ROWS = [("Dice", "dice0"), ("Dice, 1\\,px tolerance", "tol1"), ("Dice, 2\\,px tolerance", "tol2"), ("clDice", "cldice"), ("NCC", "ncc"),
        ("Curve corr.", "pixcorr")]
REGIONS = [("Model region", "reach"), ("Arteries", "artery"), ("Veins", "vein")]


def value(r, vn, reg, key):
    v = r["views"][vn]
    return v["timing"][reg].get("pixcorr") if key == "pixcorr" else v["image"][f"model_{reg}_{key}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--patients", default=None, help="text file of patient ids (default: every json in the folder)")
    a = ap.parse_args()
    d = Path(a.scores)
    pids = Path(a.patients).read_text().split() if a.patients else sorted(p.stem for p in d.glob("*.json"))
    R = [json.loads((d / f"{p}.json").read_text()) for p in pids]
    cell = lambda s: f"{s['median']:.2f} {{\\scriptsize ({s['q1']:.2f}--{s['q3']:.2f})}}"
    body, csv = [], ["metric,region,view,n,median,q1,q3"]
    for label, key in ROWS:
        cells = []
        for rname, reg in REGIONS:
            for vn in ("pa", "lat"):
                s = paper_round(summary([value(r, vn, reg, key) for r in R]), key)
                cells.append(cell(s))
                csv.append(f"{key},{reg},{vn},{s['n']},{s['median']:.4f},{s['q1']:.4f},{s['q3']:.4f}")
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    tex = "\n".join([r"\begin{tabular}{lcccccc}", r"\toprule",
                     r" & \multicolumn{2}{c}{Model region} & \multicolumn{2}{c}{Arteries} & \multicolumn{2}{c}{Veins} \\",
                     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Metric & PA & Lateral & PA & Lateral & PA & Lateral \\",
                     r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]) + "\n"
    (d / "table_isles.tex").write_text(tex)
    (d / "table_isles.csv").write_text("\n".join(csv) + "\n")
    print(f"n = {len(R)} patients\n{tex}")


if __name__ == "__main__":
    main()
