"""
Where does an ISIC model fail? Reads an eval_isic.py output folder (metrics.csv + maps/) and the preprocessed data.

Prints, at one threshold:
    - Dice per checkpoint (seed spread) and the distribution of per-image Dice (mean over seeds)
    - each poor image (Dice < --poor) classified from the first checkpoint's map:
        empty      predicted area < 2% of the image
        inverted   Dice of the complement of the prediction > 0.5 (lesion and skin swapped)
        over       predicted area > 1.5 x true area
        under      predicted area < 0.67 x true area
        shape      area roughly right but in the wrong place / wrong outline
    - Dice by lesion size, contrast and whether the lesion touches the image border
and saves a panel of the --n-worst images: image with true (green) and predicted (red) outline, mean SDF, variance.

Usage:
    python diagnose_isic.py --eval-dir runs/eval_isic/e1_val --config cfg/isic_e1.yaml --thresh 0.02 \
        --out-png figures/isic_e1_val_worst.png
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd
import yaml


def area_bins(x):
    return pd.cut(x, [0, 0.05, 0.15, 0.35, 0.6, 1.01], labels=["<5%", "5-15%", "15-35%", "35-60%", ">60%"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--config", required=True, help="for general.data_path")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--split", default="val")
    parser.add_argument("--thresh", type=float, default=0.02)
    parser.add_argument("--poor", type=float, default=0.5, help="Dice below this counts as a failure")
    parser.add_argument("--n-worst", type=int, default=12)
    parser.add_argument("--out-png", default=None)
    args = parser.parse_args()

    data_path = args.data_path or yaml.safe_load(open(args.config))["general"]["data_path"]
    meta = pd.read_csv(os.path.join(data_path, f"{args.split}.csv")).set_index("name")
    m = pd.read_csv(os.path.join(args.eval_dir, "metrics.csv"))
    m = m[~m["eval"].str.endswith("_lcc") & np.isclose(m["thresh"], args.thresh)]
    if m.empty:
        raise ValueError(f"no rows at thresh {args.thresh} in {args.eval_dir}/metrics.csv")

    print(f"== {args.eval_dir}, thresh {args.thresh}")
    print("\nDice per checkpoint (seed spread):")
    print(m.groupby("ckpt")["dice"].agg(["mean", "median"]).round(4).to_string())

    per_img = m.groupby("image")[["dice", "hd95", "bf1"]].mean()
    q = per_img["dice"].quantile([0.05, 0.1, 0.25, 0.5, 0.75, 0.9]).round(3)
    print(f"\nper-image Dice (mean over seeds): mean {per_img.dice.mean():.4f}, quantiles {q.to_dict()}")
    print(f"images with Dice < {args.poor}: {(per_img.dice < args.poor).sum()} of {len(per_img)}; "
          f"mean Dice of the rest {per_img.dice[per_img.dice >= args.poor].mean():.4f}")

    ck_dir = sorted(glob.glob(os.path.join(args.eval_dir, "maps", "*")))[0]
    rows = []
    for name in per_img.index:
        r = meta.loc[name]
        gt = cv2.imread(os.path.join(data_path, r["maskname"]), cv2.IMREAD_GRAYSCALE) > 127
        mmse = np.load(os.path.join(ck_dir, f"{name}.npz"))["mmse"].astype(np.float32)
        pred = mmse <= args.thresh
        ga, pa = gt.mean(), pred.mean()
        inv = ~pred
        dice_inv = 2 * (inv & gt).sum() / max(inv.sum() + gt.sum(), 1)
        border = gt[0].any() or gt[-1].any() or gt[:, 0].any() or gt[:, -1].any()
        kind = ""
        if per_img.loc[name, "dice"] < args.poor:
            kind = ("empty" if pa < 0.02 else "inverted" if dice_inv > 0.5 else "over" if pa > 1.5 * ga
                    else "under" if pa < 0.67 * ga else "shape")
        rows.append({"image": name, "dice": per_img.loc[name, "dice"], "gt_area": ga, "pred_area": pa,
                     "contrast": r["contrast"], "touches_border": border, "failure": kind})
    d = pd.DataFrame(rows).set_index("image")

    poor = d[d.failure != ""]
    print(f"\nfailure types (Dice < {args.poor}, first checkpoint's map):")
    print(poor.failure.value_counts().to_string() if len(poor) else "none")
    pd.set_option("display.width", 200)
    print("\nDice by true lesion area (fraction of the image):")
    print(d.groupby(area_bins(d.gt_area), observed=True)["dice"].agg(["count", "mean"]).round(3).to_string())
    print("\nDice by lesion touching the image border:")
    print(d.groupby("touches_border")["dice"].agg(["count", "mean"]).round(3).to_string())
    print("\nDice by contrast quartile (Lab Delta E lesion vs skin; NaN = no skin ring):")
    print(d.groupby(pd.qcut(d.contrast, 4), observed=True)["dice"].agg(["count", "mean"]).round(3).to_string())
    print(f"\nworst {args.n_worst} images:")
    print(d.sort_values("dice").head(args.n_worst).round(3).to_string())

    if args.out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        worst = d.sort_values("dice").head(args.n_worst)
        fig, axes = plt.subplots(len(worst), 3, figsize=(9, 3 * len(worst)))
        axes = np.atleast_2d(axes)
        for ax, (name, w) in zip(axes, worst.iterrows()):
            r = meta.loc[name]
            img = cv2.imread(os.path.join(data_path, r["filename"]), cv2.IMREAD_COLOR)
            gt = (cv2.imread(os.path.join(data_path, r["maskname"]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            maps = np.load(os.path.join(ck_dir, f"{name}.npz"))
            mmse, var = maps["mmse"].astype(np.float32), maps["var"].astype(np.float32)
            over = img.copy()
            for mask, col in ((gt, (0, 220, 0)), ((mmse <= args.thresh).astype(np.uint8), (40, 40, 255))):
                cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(over, cs, -1, col, 2)
            ax[0].imshow(over[..., ::-1]); ax[0].set_title(f"{name}\nDice {w.dice:.2f} {w.failure}", fontsize=8)
            ax[1].imshow(mmse, cmap="coolwarm", vmin=-1, vmax=1); ax[1].set_title("mean SDF", fontsize=8)
            ax[2].imshow(var, cmap="inferno"); ax[2].set_title("variance", fontsize=8)
            for a in ax:
                a.axis("off")
        fig.tight_layout()
        os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
        fig.savefig(args.out_png, dpi=90)
        print(f"\nwrote {args.out_png}")
