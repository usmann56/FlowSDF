"""
Evaluate FlowSDF checkpoints on ISIC 2018 / PH2 (data from preprocess_data/preprocess_isic.py).

Each --sz x --sz image is sampled K times as a whole (no tiling); the K SDFs are averaged (MMSE) and
thresholded (foreground = mmse <= thresh) at every --thresholds value, so the threshold can be chosen on
val and applied to test/ph2 without sampling again. Two decodings are scored per threshold:
    raw   the thresholded mask
    lcc   largest connected component with holes filled (standard single-lesion clean-up)
Metrics are computed at --sz (state this when comparing with published numbers): dice, iou, hd95, assd,
bf1 (tolerance --tol px) and the variance AUROCs of eval_monuseg.image_metrics (does the per-pixel
variance over the K samples point at errors, also beyond mere distance to the predicted contour).

Rows: eval = name of --out without a trailing _val/_test/_ph2, plus _lcc for the clean-up, so
stats_paired.py can compare conditions directly; the CSV also carries the per-image `contrast` (Lab Delta E
lesion vs skin) for the hardest-subset analysis.

Usage:
    python eval_isic.py --config cfg/isic_e1.yaml --split val --ckpt runs/isic/<run>/models/<file>.pt \
        --out runs/eval_isic/e1_val --amp
    python eval_isic.py --config cfg/isic_e1.yaml --split val --ckpt ... --out runs/eval_isic/e1_val --rescore
"""
import argparse
import glob
import json
import os
import re

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_fill_holes

from eval_monuseg import build_model, ckpt_label, image_metrics, load_cfg, sample_tiles

METRICS = ["dice", "iou", "hd95", "assd", "bf1", "var_auroc", "var_auroc_band", "dist_auroc", "dist_auroc_band",
           "var_auroc_strat"]


def largest_component_filled(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    keep = lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return binary_fill_holes(keep)


@torch.no_grad()
def predict(net, img, args, cfg, gen, device):
    """K SDF samples of one whole image; returns (K, H, W)."""
    x = torch.from_numpy((img.astype(np.float32) / 255. - 0.5) * 2).permute(2, 0, 1)[None].to(device)  # as in training
    out = []
    for s in range(0, args.k, args.batch):
        n = min(args.batch, args.k - s)
        out.append(sample_tiles(net, x.expand(n, -1, -1, -1), cfg.inference.ode_steps, cfg.fm.sigma_min,
                                args.sampler, gen, args.amp).cpu().numpy()[:, 0])
    return np.concatenate(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="training config (data path, model, fm and inference settings)")
    parser.add_argument("--ckpt", nargs="*", default=[], help=".pt checkpoints (not needed with --rescore)")
    parser.add_argument("--split", choices=["val", "test", "ph2"], required=True)
    parser.add_argument("--data-path", default=None, help="preprocessed data folder (default: general.data_path)")
    parser.add_argument("--out", required=True, help="output folder for maps and metrics")
    parser.add_argument("--k", type=int, default=25, help="samples per image")
    parser.add_argument("--batch", type=int, default=25, help="samples per forward pass")
    parser.add_argument("--sampler", choices=["official", "standard"], default="official")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05])
    parser.add_argument("--tol", type=float, default=2.0, help="boundary F1 tolerance in px")
    parser.add_argument("--band", type=float, default=5, help="band width in px for var_auroc_band")
    parser.add_argument("--sdf-trunc", type=float, default=32.0, help="SDF truncation of the preprocessing, in px")
    parser.add_argument("--amp", action="store_true", help="bf16 inference")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rescore", action="store_true", help="score the maps already saved under --out/maps")
    parser.add_argument("--resample", action="store_true",
                        help="sample again even where maps of a checkpoint already exist (default: reuse them)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images (for a quick check)")
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    data_path = args.data_path or cfg.general.data_path
    df_in = pd.read_csv(os.path.join(data_path, f"{args.split}.csv"))
    if args.limit:
        df_in = df_in.head(args.limit)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "eval_args.json"), "w") as f:
        json.dump({**vars(args), "data_path": data_path}, f, indent=2)
    base = re.sub(r"_(val|test|ph2)$", "", os.path.basename(os.path.normpath(args.out)))

    def mmse_var_iter():
        """Yields (ckpt label, row, mmse, var), sampling or reading saved maps."""
        if args.rescore:
            for ck_dir in sorted(glob.glob(os.path.join(args.out, "maps", "*"))):
                for _, r in df_in.iterrows():
                    m = np.load(os.path.join(ck_dir, f"{r['name']}.npz"))
                    yield os.path.basename(ck_dir), r, m["mmse"].astype(np.float32), m["var"].astype(np.float32)
            return
        if not args.ckpt:
            raise ValueError("--ckpt is required unless --rescore")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = build_model(cfg, device).eval()
        for ck in args.ckpt:
            net.load_state_dict(torch.load(ck, map_location=device)["state_dict"])
            label = ckpt_label(ck).replace("/", "__")
            map_dir = os.path.join(args.out, "maps", label)
            os.makedirs(map_dir, exist_ok=True)
            gen = torch.Generator(device=device).manual_seed(args.seed)
            for _, r in df_in.iterrows():
                path = os.path.join(map_dir, f"{r['name']}.npz")
                if os.path.exists(path) and not args.resample:  # already sampled (e.g. earlier seeds): reuse
                    m = np.load(path)
                    yield label, r, m["mmse"].astype(np.float32), m["var"].astype(np.float32)
                    continue
                img = cv2.imread(os.path.join(data_path, r["filename"]), cv2.IMREAD_COLOR)
                samples = predict(net, img, args, cfg, gen, device)
                mmse, var = samples.mean(0), samples.var(0)
                np.savez_compressed(path, mmse=mmse.astype(np.float16), var=var.astype(np.float16))
                # score the stored float16 maps, so reused and fresh maps give identical metrics
                yield label, r, mmse.astype(np.float16).astype(np.float32), var.astype(np.float16).astype(np.float32)

    rows = []
    for label, r, mmse, var in mmse_var_iter():
        gt = (cv2.imread(os.path.join(data_path, r["maskname"]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.int32)
        for thr in args.thresholds:
            raw = mmse <= thr
            for suffix, pred in (("", raw), ("_lcc", largest_component_filled(raw))):
                m = image_metrics(pred, gt, var, args.tol, args.band, mmse=mmse, thresh=thr, sdf_trunc=args.sdf_trunc)
                m.pop("aji")  # one lesion per image: no instances to score
                rows.append({"eval": base + suffix, "split": args.split, "ckpt": label, "image": r["name"],
                             "thresh": thr, "contrast": r["contrast"], **m})
        if len(rows) % (200 * len(args.thresholds)) == 0:
            print(f"{label}: {len(rows) // (2 * len(args.thresholds))} images scored", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    cols = ["dice", "iou", "hd95", "bf1", "var_auroc_strat"]
    summary = df.groupby(["eval", "thresh", "ckpt"])[cols].mean().groupby(["eval", "thresh"]).mean()
    hard = df[df["contrast"] <= df.drop_duplicates("image")["contrast"].quantile(0.1)]
    summary["dice_hard10"] = hard.groupby(["eval", "thresh", "ckpt"])["dice"].mean().groupby(["eval", "thresh"]).mean()
    with pd.option_context("display.width", 200, "display.max_rows", None, "display.precision", 4):
        print("\nmean over images and checkpoints (dice_hard10: lowest-contrast 10% of images):\n", summary)
    print(f"\nwrote {os.path.join(args.out, 'metrics.csv')}")
