"""
Build the FlowSDF ISIC 2018 (Task 1) dataset, plus PH2 for cross-dataset testing.

Splits are the official ISIC 2018 ones, so results are comparable to published numbers:
    train  2594 images   (ISIC2018_Task1-2_Training_Input / ISIC2018_Task1_Training_GroundTruth)
    val     100 images   (ISIC2018_Task1-2_Validation_Input / ISIC2018_Task1_Validation_GroundTruth)
    test   1000 images   (ISIC2018_Task1-2_Test_Input / ISIC2018_Task1_Test_GroundTruth)
    ph2     200 images   (PH2: IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp, IMDxxx/IMDxxx_lesion/IMDxxx_lesion.bmp)
Train on train, choose every setting on val, score test and ph2 once.

Each image is resized to --sz x --sz (aspect ratio not kept, as is common for ISIC), the mask with linear
interpolation and a 0.5 threshold. The SDF uses compute_sdf from preprocess_monuseg.py (negative inside,
truncated at +-thresh px, scaled to [-1, 1]). A lesion is hundreds of px across at 256, so the truncation is
larger than MoNuSeg's 15 px; boundary.sdf_trunc in the E2/E3 configs must match --thresh.

Per image the CSV also stores `contrast`: the CIE76 colour difference (Delta E, Lab) between the mean colour
of the lesion and of a --ring px band of skin around it, computed at --sz. The lowest-contrast decile of the
test set is the "hardest subset". NaN when the lesion leaves too little skin around it.

Output layout (point data_path at <out>/ with a trailing slash; the folder name must contain 'rgb'):
    <out>/{train,val,test,ph2}.csv           filename, maskname, maskdtname, name, contrast, orig_h, orig_w
    <out>/<split>/images/<name>.png          RGB image, --sz x --sz
    <out>/<split>/masks/<name>.png           binary mask (0/255)
    <out>/<split>/sdf/<name>.npy             float32 SDF in [-1, 1]

Usage:
    python preprocess_data/preprocess_isic.py --isic-root /data/.../raw/isic2018 \
        --ph2-root /data/.../raw/PH2Dataset --out /data/.../datasets/isic2018_rgb
"""
import argparse
import os
import sys
from functools import partial
from glob import glob
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_monuseg import compute_sdf  # noqa: E402

ISIC_DIRS = {
    "train": ("ISIC2018_Task1-2_Training_Input", "ISIC2018_Task1_Training_GroundTruth"),
    "val": ("ISIC2018_Task1-2_Validation_Input", "ISIC2018_Task1_Validation_GroundTruth"),
    "test": ("ISIC2018_Task1-2_Test_Input", "ISIC2018_Task1_Test_GroundTruth"),
}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def files_by_stem(root, exts):
    out = {}
    for f in glob(os.path.join(root, "**", "*"), recursive=True):
        if f.lower().endswith(exts) and "__MACOSX" not in f and not os.path.basename(f).startswith("._"):
            out[os.path.splitext(os.path.basename(f))[0]] = f
    return out


def isic_pairs(root, split):
    img_dir, gt_dir = (os.path.join(root, d) for d in ISIC_DIRS[split])
    for d in (img_dir, gt_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"{d} not found: unzip the official ISIC 2018 Task 1 archives into --isic-root")
    imgs = files_by_stem(img_dir, IMG_EXTS)
    gts = {k[: -len("_segmentation")]: v for k, v in files_by_stem(gt_dir, (".png",)).items() if k.endswith("_segmentation")}
    return [(n, imgs[n], gts[n]) for n in sorted(set(imgs) & set(gts))]


def ph2_pairs(root):
    files = files_by_stem(root, (".bmp",))
    return [(n, files[n], files[n + "_lesion"]) for n in sorted(files) if n + "_lesion" in files]


def contrast(img, mask, ring):
    """CIE76 Delta E between the mean Lab colour of the lesion and of a `ring` px band of skin around it."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))
    band = cv2.dilate(mask.astype(np.uint8), k).astype(bool) & ~mask
    if mask.sum() < 20 or band.sum() < 50:
        return np.nan
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)  # L in [0, 100]
    return float(np.linalg.norm(lab[mask].mean(0) - lab[band].mean(0)))


def process(item, split, out, sz, thresh, ring):
    name, img_path, gt_path = item
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if img is None or gt is None:
        raise RuntimeError(f"cannot read {img_path} or {gt_path}")
    h, w = img.shape[:2]
    img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
    mask = cv2.resize((gt > 127).astype(np.float32), (sz, sz), interpolation=cv2.INTER_LINEAR) >= 0.5
    rel = {"filename": f"{split}/images/{name}.png", "maskname": f"{split}/masks/{name}.png",
           "maskdtname": f"{split}/sdf/{name}.npy"}
    cv2.imwrite(os.path.join(out, rel["filename"]), img)
    cv2.imwrite(os.path.join(out, rel["maskname"]), mask.astype(np.uint8) * 255)
    np.save(os.path.join(out, rel["maskdtname"]), compute_sdf(mask.astype(np.int32), thresh))
    return {**rel, "name": name, "contrast": contrast(img, mask, ring), "orig_h": h, "orig_w": w}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--isic-root", required=True, help="folder with the unzipped official ISIC 2018 Task 1 archives")
    parser.add_argument("--ph2-root", default=None, help="unzipped PH2 dataset (optional)")
    parser.add_argument("--out", required=True, help="output folder; its name must contain 'rgb'")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test", "ph2"])
    parser.add_argument("--sz", type=int, default=256, help="image size, must match general.sz")
    parser.add_argument("--thresh", type=float, default=32.0, help="SDF truncation distance in px (at --sz)")
    parser.add_argument("--ring", type=int, default=10, help="width in px of the skin band for `contrast`")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if "rgb" not in os.path.basename(os.path.normpath(args.out)):
        raise ValueError("--out folder name must contain 'rgb' (the dataloader reads colour images only then)")

    for split in args.splits:
        if split == "ph2":
            if args.ph2_root is None:
                print("[ph2] skipped (no --ph2-root)")
                continue
            items = ph2_pairs(args.ph2_root)
        else:
            items = isic_pairs(args.isic_root, split)
        if not items:
            raise RuntimeError(f"[{split}] no image/mask pairs found")
        for d in ("images", "masks", "sdf"):
            os.makedirs(os.path.join(args.out, split, d), exist_ok=True)
        with Pool(args.workers) as pool:
            rows = pool.map(partial(process, split=split, out=args.out, sz=args.sz, thresh=args.thresh,
                                    ring=args.ring), items, chunksize=8)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, f"{split}.csv"), index=False)
        print(f"[{split}] {len(df)} images; contrast median {df.contrast.median():.1f}, "
              f"10th pct {df.contrast.quantile(0.1):.1f}, missing {df.contrast.isna().sum()}", flush=True)
