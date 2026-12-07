"""
Summarise ISIC evaluations (eval_isic.py output folders) per condition, at a threshold chosen on validation.

Validation (--choose): the threshold of each condition is the one with the best mean Dice (mean over seeds),
saved to --thresholds-json. Test / PH2 (--use): the saved thresholds are applied unchanged.

Per condition (mean over seeds): mean and median Dice, failure rate (share of images with Dice < --fail),
HD95, BF1, Dice on the lowest-contrast 10% (cut-off from this split), the pixel-level variance AUROC beyond
contour distance (var_auroc_strat), and img_unc_auroc: how well the image's mean per-pixel variance flags the
failed images (AUROC, per seed, then averaged). The last needs the saved maps.

--out-csv writes one row per (condition, seed, image) at the chosen threshold with thresh = "valbest", so
stats_paired.py compares conditions directly, failure rate included (column `fail`), e.g.
    python stats_paired.py results/isic_val_best.csv --compare e2:e1cont e3:e1cont e3b:e1cont e3:e2

Usage:
    python summarize_isic.py --eval-dirs runs/eval_isic/{e1,e1cont,e2,e3,e3b}_val --choose \
        --thresholds-json results/isic_thresholds.json --out-csv results/isic_val_best.csv
    python summarize_isic.py --eval-dirs runs/eval_isic/{e1,e1cont,e2,e3,e3b}_test --use \
        --thresholds-json results/isic_thresholds.json --out-csv results/isic_test_best.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from eval_monuseg import auroc


def image_uncertainty(eval_dir, ckpt, image):
    path = os.path.join(eval_dir, "maps", ckpt, f"{image}.npz")
    return float(np.load(path)["var"].astype(np.float32).mean()) if os.path.exists(path) else np.nan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dirs", nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--choose", action="store_true", help="choose thresholds (validation) and save them")
    mode.add_argument("--use", action="store_true", help="apply saved thresholds (test / PH2)")
    parser.add_argument("--thresholds-json", required=True)
    parser.add_argument("--decoding", choices=["raw", "lcc"], default="raw")
    parser.add_argument("--fail", type=float, default=0.5, help="Dice below this counts as a failed image")
    parser.add_argument("--out-csv", default=None)
    args = parser.parse_args()

    frames = []
    for d in args.eval_dirs:
        m = pd.read_csv(os.path.join(d, "metrics.csv"))
        m = m[m["eval"].str.endswith("_lcc") == (args.decoding == "lcc")].copy()
        m["cond"] = m["eval"].str.replace("_lcc$", "", regex=True)
        m["eval_dir"] = d
        frames.append(m)
    df = pd.concat(frames, ignore_index=True)

    if args.choose:
        per_thr = df.groupby(["cond", "thresh", "ckpt"])["dice"].mean().groupby(["cond", "thresh"]).mean()
        chosen = {c: float(per_thr.loc[c].idxmax()) for c in df["cond"].unique()}
        os.makedirs(os.path.dirname(os.path.abspath(args.thresholds_json)), exist_ok=True)
        json.dump({"decoding": args.decoding, "thresholds": chosen}, open(args.thresholds_json, "w"), indent=2)
        print(f"chose thresholds on validation, saved to {args.thresholds_json}: {chosen}")
    else:
        saved = json.load(open(args.thresholds_json))
        if saved["decoding"] != args.decoding:
            raise ValueError(f"thresholds were chosen for decoding={saved['decoding']}")
        chosen = saved["thresholds"]
        missing = set(df["cond"]) - set(chosen)
        if missing:
            raise ValueError(f"no saved threshold for {missing}")

    best = df[np.isclose(df["thresh"], df["cond"].map(chosen))].copy()
    best["fail"] = (best["dice"] < args.fail).astype(float)
    cut = best.drop_duplicates("image")["contrast"].quantile(0.1)
    best["hard"] = best["contrast"] <= cut
    best["img_unc"] = [image_uncertainty(r.eval_dir, r.ckpt, r.image) for r in best.itertuples()]

    rows = []
    for (cond, ck), g in best.groupby(["cond", "ckpt"]):
        rows.append({"cond": cond, "ckpt": ck, "thresh": chosen[cond], "dice": g.dice.mean(),
                     "dice_median": g.dice.median(), "fail_rate": g.fail.mean(), "hd95": g.hd95.mean(),
                     "bf1": g.bf1.mean(), "dice_hard10": g.dice[g.hard].mean(),
                     "var_auroc_strat": g.var_auroc_strat.mean(),
                     "img_unc_auroc": auroc(g.img_unc.values, g.fail.values.astype(bool))})
    per_seed = pd.DataFrame(rows)
    cols = ["thresh", "dice", "dice_median", "fail_rate", "hd95", "bf1", "dice_hard10", "var_auroc_strat", "img_unc_auroc"]
    summary = per_seed.groupby("cond")[cols].mean()
    summary["dice_seed_sd"] = per_seed.groupby("cond")["dice"].std()
    summary["n_seeds"] = per_seed.groupby("cond").size()
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.precision", 4):
        print(f"\n{args.decoding} decoding, threshold chosen on validation; mean over seeds "
              f"(fail: Dice < {args.fail}; hard10: contrast <= {cut:.1f}):")
        print(summary)

    if args.out_csv:
        out = best.drop(columns=["eval", "eval_dir", "hard"]).rename(columns={"cond": "eval"})
        out["thresh"] = "valbest"
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        out.to_csv(args.out_csv, index=False)
        print(f"\nwrote {args.out_csv} (for stats_paired.py)")
