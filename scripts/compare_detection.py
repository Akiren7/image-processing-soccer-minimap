"""Off-the-shelf vs fine-tuned detector side by side (mean ± std over clips).

Reads the per-clip tables written by scripts/eval_detection_baseline.py and writes
results/tables/detection_comparison_<split>.csv.

usage:
  python scripts/eval_detection_baseline.py --every 5 --tag baseline_e5
  python scripts/eval_detection_baseline.py --every 5 --weights weights/detector_gsr_best.pt --tag finetuned_e5
  python scripts/compare_detection.py --tags baseline_e5 finetuned_e5
"""
from __future__ import annotations

import argparse

import pandas as pd

from soccer_minimap.config import REPO_ROOT

COLS = ["P", "R", "F1", "ball_P", "ball_R", "foot_err_mean_m", "ms_per_frame"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--tags", nargs="+", default=["baseline_e5", "finetuned_e5"])
    args = ap.parse_args()

    tables = REPO_ROOT / "results" / "tables"
    rows = []
    for tag in args.tags:
        df = pd.read_csv(tables / f"detection_{tag}_{args.split}.csv")
        for _, r in df.iterrows():
            rows.append({"model": tag, "clip": r["clip"], **{c: r[c] for c in COLS}})
        rows.append({"model": tag, "clip": "mean ± std",
                     **{c: f"{df[c].mean():.3f} ± {df[c].std():.3f}" for c in COLS}})
    out = pd.DataFrame(rows)
    p = tables / f"detection_comparison_{args.split}.csv"
    out.to_csv(p, index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print("wrote", p.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()
