"""
Watershed decoding of saved FlowSDF maps (E4): instances from the SDF geometry, without running the model again.

The current decoding (eval_monuseg.py / eval_thresholds.py) takes the 4-connected components of
mmse <= thresh as instances. In the training targets the SDF is exactly 0 on the line where two nuclei
touch (compute_sdf in preprocess_monuseg.py), so any foreground threshold above 0 joins touching nuclei
into one instance and AJI drops. Here the foreground and the instance split are decided separately:

    foreground  fg      = mmse <= fg_thresh                    (same pixels as threshold decoding)
    seeds       markers = components of mmse <= -seed_thresh  (deep nucleus interiors, >= --min-seed-area px)
                          with --hmin h > 0: only regional minima of depth >= h that also lie below -seed_thresh
    instances   marker-controlled watershed on mmse, restricted to fg; a foreground component that holds
                no seed keeps a label of its own, so the foreground (and Dice, BF1, HD95) is unchanged

Only the instance split changes, so AJI is the metric to watch. Per image it also reports
    n_pred       number of predicted instances
    merged_frac  share of GT nuclei whose best-matching prediction is also the best match of another GT nucleus
    split_frac   share of GT nuclei covered >= 20% each by two or more predictions

Rows: eval = condition for threshold decoding (connected components), and <condition>_ws_s<seed>_h<hmin>
for watershed, with thresh = fg_thresh, so stats_paired.py compares them directly, e.g.
    python stats_paired.py runs/eval/ws_test.csv --compare e1cont_ws_s0.2_h0:e1cont --thresholds 0.03

Usage (validation sweep, pick the setting on --select-on, then score test once with that setting):
    python watershed_decode.py --eval-dirs runs/eval/e1cont_val runs/eval/final_e2_val \
        runs/eval/final_e3_val runs/eval/final_e3b_val \
        --raw-train-dir /data/.../raw/monuseg_train --out runs/eval/ws_val.csv --vis-dir runs/eval/ws_vis
    python watershed_decode.py --eval-dirs runs/eval/test/e1cont runs/eval/test/e2 runs/eval/test/e3 \
        runs/eval/test/e3b --raw-test-dir /data/.../raw/monuseg_test --fg 0.0 0.03 --seed 0.2 --hmin 0 \
        --out runs/eval/ws_test.csv
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import pandas as pd
from skimage.morphology import h_minima
from skimage.segmentation import watershed

from eval_monuseg import image_metrics
from preprocess_data.preprocess_monuseg import find_files, load_sample
from stats_paired import condition

METRICS = ["dice", "iou", "hd95", "assd", "bf1", "aji", "n_pred", "merged_frac", "split_frac"]


def components(mask):
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)[1]


def seed_markers(mmse, fg, seed, hmin, min_area):
    """Labelled seeds: deep interiors (or deep regional minima with hmin > 0), inside the foreground."""
    deep = (mmse <= -seed) & fg
    if hmin > 0:
        return components(h_minima(mmse, hmin).astype(bool) & deep)
    markers = components(deep)
    small = np.bincount(markers.ravel()) < min_area
    small[0] = False
    markers[small[markers]] = 0
    return markers


def watershed_instances(mmse, fg, seed, hmin, min_area):
    markers = seed_markers(mmse, fg, seed, hmin, min_area)
    # foreground components without a seed become instances of their own (else they would be dropped)
    fg_lab = components(fg)
    seeded = np.zeros(fg_lab.max() + 1, bool)
    seeded[np.unique(fg_lab[markers > 0])] = True
    orphan = fg & ~seeded[fg_lab]
    markers[orphan] = fg_lab[orphan] + markers.max()
    return watershed(mmse, markers, mask=fg, connectivity=1), markers


def match_stats(gt_inst, pred_inst):
    n_g, n_p = gt_inst.max() + 1, pred_inst.max() + 1
    inter = np.bincount(gt_inst.ravel() * n_p + pred_inst.ravel(), minlength=n_g * n_p).reshape(n_g, n_p)
    area_g = inter.sum(1)[1:]
    inter = inter[1:, 1:]
    present = area_g > 0
    inter, area_g = inter[present], area_g[present]
    out = {"n_pred": int((np.bincount(pred_inst.ravel())[1:] > 0).sum())}
    if len(area_g) == 0 or inter.shape[1] == 0:
        return {**out, "merged_frac": np.nan, "split_frac": np.nan}
    best, hit = inter.argmax(1), inter.max(1) > 0
    shared = np.bincount(best[hit], minlength=inter.shape[1])
    out["merged_frac"] = float((hit & (shared[best] >= 2)).mean())
    out["split_frac"] = float(((inter >= 0.2 * area_g[:, None]).sum(1) >= 2).mean())
    return out


def score(pred, inst_pred, gt_inst, tol):
    return {**image_metrics(pred, gt_inst, None, tol, pred_inst=inst_pred), **match_stats(gt_inst, inst_pred)}


def colorize(lab, seed=0):
    colors = np.random.default_rng(seed).uniform(0.25, 1.0, (lab.max() + 1, 3))
    colors[0] = 0
    return colors[lab]


def count(lab):
    """Number of instances (labels need not be consecutive)."""
    return len(np.unique(lab)) - (lab == 0).any()


def save_panel(path, img, gt_inst, mmse, fg, markers, cc, ws, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("image", img[..., ::-1]), ("mean SDF", mmse), ("foreground + seeds", None),
              (f"connected components ({count(cc)})", colorize(cc)), (f"watershed ({count(ws)})", colorize(ws)),
              (f"ground truth ({count(gt_inst)})", colorize(gt_inst))]
    fig, axes = plt.subplots(1, 6, figsize=(30, 5.5))
    for ax, (name, im) in zip(axes, panels):
        if name == "mean SDF":
            ax.imshow(im, cmap="coolwarm", vmin=-0.5, vmax=0.5)
        elif im is None:
            ax.imshow(fg, cmap="gray", vmin=0, vmax=2)
            ax.contour(markers > 0, levels=[0.5], colors="red", linewidths=0.6)
        else:
            ax.imshow(im)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dirs", nargs="+", required=True, help="output folders of eval_monuseg.py (with maps/)")
    parser.add_argument("--raw-train-dir", help="raw MoNuSeg training folder (for val results)")
    parser.add_argument("--raw-test-dir", help="raw MoNuSeg test folder (for test results)")
    parser.add_argument("--fg", nargs="+", type=float, default=[0.0, 0.03, 0.05], help="foreground thresholds")
    parser.add_argument("--seed", nargs="+", type=float, default=[0.15, 0.2, 0.25, 0.3],
                        help="seed depth thresholds (x sdf_trunc = px inside the nucleus)")
    parser.add_argument("--hmin", nargs="+", type=float, default=[0.0, 0.05], help="h-minima depth; 0 = off")
    parser.add_argument("--min-seed-area", type=int, default=3, help="drop smaller seeds (px, hmin = 0 only)")
    parser.add_argument("--select-on", default="e1cont", help="condition whose ranking of settings is printed")
    parser.add_argument("--out", required=True, help="per-image CSV")
    parser.add_argument("--vis-dir", default=None, help="save panels for the first checkpoint of each eval dir")
    parser.add_argument("--vis", nargs=3, type=float, default=[0.03, 0.2, 0.0], metavar=("FG", "SEED", "HMIN"),
                        help="setting shown in the panels")
    args = parser.parse_args()

    cache, rows = {}, []
    for d in args.eval_dirs:
        ev = json.load(open(os.path.join(d, "eval_args.json")))
        raw = args.raw_train_dir if ev["split"] == "val" else args.raw_test_dir
        if raw is None:
            raise ValueError(f"{d} is a {ev['split']} evaluation; pass --raw-{'train' if ev['split'] == 'val' else 'test'}-dir")
        images, annots = find_files(raw, (".tif", ".tiff", ".png")), find_files(raw, (".xml",))
        cond = condition(os.path.basename(os.path.normpath(d)))
        for c, ck_dir in enumerate(sorted(glob.glob(os.path.join(d, "maps", "*")))):
            for f in sorted(glob.glob(os.path.join(ck_dir, "*.npz"))):
                name = os.path.splitext(os.path.basename(f))[0]
                if name not in cache:
                    img, _, _, inst = load_sample(images[name], annots[name], ev["resize"], thresh=15.0)
                    cache[name] = (img, inst)
                img, gt_inst = cache[name]
                mmse = np.load(f)["mmse"].astype(np.float32)
                base = {"ckpt": os.path.basename(ck_dir), "image": name}
                for fg_t in args.fg:
                    fg = mmse <= fg_t
                    cc = components(fg)
                    rows.append({"eval": cond, **base, "thresh": fg_t, "method": "cc", "seed": np.nan,
                                 "hmin": np.nan, **score(fg, cc, gt_inst, ev["tol"])})
                    for s in args.seed:
                        for h in args.hmin:
                            ws, markers = watershed_instances(mmse, fg, s, h, args.min_seed_area)
                            rows.append({"eval": f"{cond}_ws_s{s:g}_h{h:g}", **base, "thresh": fg_t, "method": "ws",
                                         "seed": s, "hmin": h, **score(fg, ws, gt_inst, ev["tol"])})
                            if args.vis_dir and c == 0 and np.allclose([fg_t, s, h], args.vis):
                                os.makedirs(args.vis_dir, exist_ok=True)
                                save_panel(os.path.join(args.vis_dir, f"{cond}_{name}.png"), img, gt_inst, mmse, fg,
                                           markers, cc, ws, f"{cond} {name}  fg<={fg_t:g}  seed<=-{s:g}  hmin {h:g}")
            print(f"scored {d} / {os.path.basename(ck_dir)}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)

    # mean over images, then over checkpoints (seeds)
    df["cond"] = df["eval"].str.replace(r"_ws_.*$", "", regex=True)
    keys = ["cond", "method", "seed", "hmin", "thresh"]
    summary = df.groupby(keys + ["ckpt"], dropna=False)[METRICS].mean().groupby(keys, dropna=False).mean()
    cols = ["dice", "bf1", "aji", "n_pred", "merged_frac", "split_frac"]
    with pd.option_context("display.width", 250, "display.max_rows", None, "display.precision", 4):
        print("\nthreshold decoding (connected components), mean over images and checkpoints:")
        print(summary.xs("cc", level="method")[cols].droplevel(["seed", "hmin"]))
        if args.select_on in summary.index.get_level_values("cond"):
            sel = summary.xs((args.select_on, "ws"), level=("cond", "method"))[cols]
            print(f"\nwatershed settings on {args.select_on}, best AJI first (choose here, on validation only):")
            print(sel.sort_values("aji", ascending=False).head(15))
    print(f"\nwrote {args.out}")
