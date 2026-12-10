"""TAIR cohort table (paper Table: arterial projection agreement on artery pixels): Dice, Dice with 1 / 2 px tolerance, clDice, NCC
(tau 0.05) and per-pixel curve correlation, PA and lateral views; median (25th-75th percentile) over patients.
Reads <scores>/<pid>.json (score.py). Writes <scores>/table_tair.tex and table_tair.csv.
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


def value(r, vn, key):
    v = r["views"][vn]
    return v["timing"]["artery"].get("pixcorr") if key == "pixcorr" else v["image"][f"model_artery_{key}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--patients", default=None)
    a = ap.parse_args()
    d = Path(a.scores)
    pids = Path(a.patients).read_text().split() if a.patients else sorted(p.stem for p in d.glob("*.json"))
    R = [json.loads((d / f"{p}.json").read_text()) for p in pids]
    cell = lambda s: f"{s['median']:.2f} {{\\scriptsize ({s['q1']:.2f}--{s['q3']:.2f})}}"
    body, csv = [], ["metric,view,n,median,q1,q3"]
    for label, key in ROWS:
        cells = []
        for vn in ("pa", "lat"):
            s = paper_round(summary([value(r, vn, key) for r in R]), key)
            cells.append(cell(s))
            csv.append(f"{key},{vn},{s['n']},{s['median']:.4f},{s['q1']:.4f},{s['q3']:.4f}")
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    tex = "\n".join([r"\begin{tabular}{lcc}", r"\toprule", r" & \multicolumn{2}{c}{Arteries} \\", r"\cmidrule(lr){2-3}",
                     r"Metric & PA & Lateral \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]) + "\n"
    (d / "table_tair.tex").write_text(tex)
    (d / "table_tair.csv").write_text("\n".join(csv) + "\n")
    print(f"n = {len(R)} patients\n{tex}")


if __name__ == "__main__":
    main()
