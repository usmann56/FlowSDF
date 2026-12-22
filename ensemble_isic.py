"""
Seed ensembles for ISIC 2018 / PH2 from the SDF maps already saved by eval_isic.py (no sampling, no GPU).

Question (step (a) of the plan): do the five training seeds disagree on the confident whole-lesion failures that
the within-model sample variance misses, and does averaging them reduce those failures?

For each image, condition c and its S seeds (s = 1..S), with mmse_s and var_s the per-seed mean and variance
over K samples:
    ensemble prediction   m_ens   = mean_s mmse_s          (SDFs averaged, so partial agreement still counts)
    within-model variance U_w     = mean_s var_s           (what E3 weighted by: sample spread of one model)
    between-seed spread   U_b     = var_s  mmse_s          (disagreement between independently trained models)
    total                 U_t     = U_w + U_b              (law of total variance over seeds and samples)

Two steps:

  score      one condition and split: threshold sweep on m_ens, every metric of eval_isic.py (variance AUROCs on
             U_t), plus pixel-level AUROCs of U_w and U_b and the image means of U_w, U_b.
             -> runs/eval_isic/ens/<cond>_<split>/metrics.csv

  summarize  chooses the ensemble threshold per condition on validation (best mean Dice; saved to JSON) and
             applies it to test/PH2, then compares with single models (results/isic5_<split>_best.csv):
               1. ensemble vs single model (mean over seeds): Dice, failure rate, BF1, HD95, TJ, low-contrast Dice,
                  paired over images (bootstrap CI, sign-flip p)
               2. failure decomposition: images where 0, some, or all seeds fail, and how the ensemble does on each
               3. flagging failures (image level): own within-model variance vs between-seed spread, for single-
                  model failures overall and for the confident ones (own variance below the seed's median)
               4. pixel level: error AUROC of within / between / total variance, also at matched contour distance
             -> results/ens_<split>_best.csv, results/ens_thresholds.json, results/ens_summary.txt

Usage (on the cluster, after eval_isic.py has saved maps for all seeds):
    python ensemble_isic.py score --config cfg/isic_e2.yaml --split val --eval-dir runs/eval_isic/e2_val
    python ensemble_isic.py summarize --conds e1 e1cont e2 e3 e3b
"""
import argparse
import glob
import json
import os
import re

import cv2
import numpy as np
import pandas as pd

THRESHOLDS = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05]
METRICS = ["dice", "fail", "bf1", "hd95", "tj"]


def seed_of(label):
    m = re.search(r"seed(\d+)", str(label))
    return int(m.group(1)) if m else -1


def combine(maps):
    """maps: list of (mmse, var) per seed -> (m_ens, U_w, U_b)."""
    mm = np.stack([m for m, _ in maps])
    vv = np.stack([v for _, v in maps])
    return mm.mean(0), vv.mean(0), mm.var(0)


# ------------------------------------------------------------------------------------------------ score
def cmd_score(args):
    from eval_monuseg import auroc, image_metrics, load_cfg, stratified_auroc

    cfg = load_cfg(args.config)
    data_path = args.data_path or cfg.general.data_path
    df_in = pd.read_csv(os.path.join(data_path, f"{args.split}.csv"))
    if args.limit:
        df_in = df_in.head(args.limit)
    ck_dirs = sorted(d for d in glob.glob(os.path.join(args.eval_dir, "maps", "*")) if os.path.isdir(d))
    seeds = sorted(seed_of(os.path.basename(d)) for d in ck_dirs)
    if len(ck_dirs) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError(f"need maps of >= 2 distinct seeds under {args.eval_dir}/maps, found seeds {seeds}")
    if args.n_seeds and len(ck_dirs) != args.n_seeds:
        raise ValueError(f"expected {args.n_seeds} seeds, found {len(ck_dirs)}: {seeds}")
    cond = re.sub(r"_(val|test|ph2)$", "", os.path.basename(os.path.normpath(args.eval_dir)))
    out_dir = args.out or os.path.join(os.path.dirname(os.path.normpath(args.eval_dir)), "ens", f"{cond}_{args.split}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"{cond} {args.split}: {len(df_in)} images, seeds {seeds} -> {out_dir}", flush=True)

    rows = []
    for n, (_, r) in enumerate(df_in.iterrows()):
        maps = []
        for d in ck_dirs:
            z = np.load(os.path.join(d, f"{r['name']}.npz"))
            maps.append((z["mmse"].astype(np.float32), z["var"].astype(np.float32)))
        m_ens, u_w, u_b = combine(maps)
        u_t = u_w + u_b
        gt = (cv2.imread(os.path.join(data_path, r["maskname"]), cv2.IMREAD_GRAYSCALE) > 127).astype(np.int32)
        for thr in args.thresholds:
            pred = m_ens <= thr
            m = image_metrics(pred, gt, u_t, args.tol, args.band, mmse=m_ens, thresh=thr, sdf_trunc=args.sdf_trunc)
            m.pop("aji")  # one lesion per image
            err = pred != (gt > 0)
            dist = np.abs(m_ens - thr) * args.sdf_trunc  # ~ px to the predicted contour
            m.update(w_auroc=auroc(u_w.ravel(), err.ravel()), b_auroc=auroc(u_b.ravel(), err.ravel()),
                     w_auroc_strat=stratified_auroc(u_w, err, dist), b_auroc_strat=stratified_auroc(u_b, err, dist))
            rows.append({"eval": f"{cond}_ens", "cond": cond, "split": args.split, "n_seeds": len(ck_dirs),
                         "image": r["name"], "thresh": thr, "contrast": r["contrast"],
                         "unc_within": float(u_w.mean()), "unc_between": float(u_b.mean()),
                         "unc_total": float(u_t.mean()), **m})
        if (n + 1) % 100 == 0:
            print(f"  {n + 1} images", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    print(df.groupby("thresh")[["dice", "bf1", "hd95"]].mean().round(4))
    print(f"wrote {os.path.join(out_dir, 'metrics.csv')}")


# ------------------------------------------------------------------------------------------------ summarize
def rank_auroc(score, label):
    """Image-level AUROC (ties averaged); NaN scores dropped; NaN if one class is missing."""
    score, label = np.asarray(score, float), np.asarray(label, float) > 0.5
    ok = ~np.isnan(score)
    score, label = score[ok], label[ok]
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(score).rank().values
    return (ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def paired(a, b):
    """Mean of a - b over images, 95% bootstrap CI, sign-flip p (helpers from stats_paired.py)."""
    from stats_paired import bootstrap_ci, sign_flip_p
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    lo, hi = bootstrap_ci(d)
    return d.mean(), lo, hi, sign_flip_p(d)


def cmd_summarize(args):
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    ens = {split: pd.concat([pd.read_csv(os.path.join(args.ens_root, f"{c}_{split}", "metrics.csv"))
                             for c in args.conds], ignore_index=True) for split in args.splits}

    # ensemble threshold per condition: best mean Dice on validation, then applied unchanged to test / PH2
    if args.choose:
        if "val" not in ens:
            raise ValueError("choosing thresholds needs the val split (or pass --no-choose)")
        v = ens["val"].groupby(["cond", "thresh"])["dice"].mean()
        chosen = {c: float(v.loc[c].idxmax()) for c in args.conds}
        with open(args.thresholds_json, "w") as f:
            json.dump({"decoding": "raw", "thresholds": chosen}, f, indent=2)
        say(f"ensemble thresholds chosen on validation (saved to {args.thresholds_json}): {chosen}")
    else:
        with open(args.thresholds_json) as f:
            chosen = json.load(f)["thresholds"]
        say(f"ensemble thresholds from {args.thresholds_json}: {chosen}")

    for split in args.splits:
        e = ens[split]
        e = e[np.isclose(e["thresh"], e["cond"].map(chosen))].copy()
        e["fail"] = (e["dice"] < args.fail).astype(float)
        e["tj"] = np.where(e["iou"] >= 0.65, e["iou"], 0.0)
        e.to_csv(os.path.join(args.out_dir, f"ens_{split}_best.csv"), index=False)

        s = pd.read_csv(args.single_csv.format(split=split))
        s["cond"] = s["eval"]
        s["seed"] = s["ckpt"].map(seed_of)
        s["fail"] = (s["dice"] < args.fail).astype(float)
        s["tj"] = np.where(s["iou"] >= 0.65, s["iou"], 0.0)
        cut = s.drop_duplicates("image")["contrast"].quantile(0.1)
        hard_imgs = set(s.loc[s["contrast"] <= cut, "image"])

        say(f"\n==================== {split} ({e['image'].nunique()} images) ====================")
        say("1. ensemble of the seeds vs single model (single = per-image mean over seeds); "
            "diff = ensemble - single, 95% CI over images, sign-flip p")
        say(f"{'cond':8s} {'metric':9s} {'single':>8s} {'ensemble':>9s} {'diff':>8s} {'95% CI':>19s} {'p':>7s}")
        for c in args.conds:
            sc = s[s["cond"] == c].groupby("image")[METRICS].mean()
            ec = e[e["cond"] == c].set_index("image")[METRICS].reindex(sc.index)
            for m in METRICS:
                d, lo, hi, p = paired(ec[m], sc[m])
                say(f"{c:8s} {m:9s} {sc[m].mean():8.4f} {ec[m].mean():9.4f} {d:+8.4f} [{lo:+.4f}, {hi:+.4f}] {p:7.4f}")
            hs = sc.loc[sc.index.isin(hard_imgs), "dice"].mean()
            he = ec.loc[ec.index.isin(hard_imgs), "dice"].mean()
            say(f"{c:8s} {'dice_hard':9s} {hs:8.4f} {he:9.4f} {he - hs:+8.4f}   (lowest-contrast 10%: contrast <= {cut:.1f})")

        say("\n2. failure decomposition: per image, number of seeds with Dice < 0.5")
        say(f"{'cond':8s} {'0 fail':>7s} {'some':>6s} {'all':>6s} | ensemble fail rate: 0 / some / all | "
            f"share of single-model failures that are on 'all' images")
        for c in args.conds:
            sc = s[s["cond"] == c]
            nf = sc.groupby("image")["fail"].sum()
            k = int(sc.groupby("image")["fail"].count().max())
            grp = pd.Series(np.where(nf == 0, "0", np.where(nf == k, "all", "some")), index=nf.index)
            ef = e[e["cond"] == c].set_index("image")["fail"].reindex(nf.index)
            rates = ef.groupby(grp).mean()
            share_all = sc.loc[sc["image"].isin(grp.index[grp == "all"]), "fail"].sum() / max(sc["fail"].sum(), 1)
            say(f"{c:8s} {(grp == '0').sum():7d} {(grp == 'some').sum():6d} {(grp == 'all').sum():6d} | "
                f"{rates.get('0', np.nan):.2f} / {rates.get('some', np.nan):.2f} / {rates.get('all', np.nan):.2f}"
                f"                | {share_all:.2f}")

        say("\n3. flagging failed images, image-level AUROC")
        say("   single-model failures (one row per seed and image): own within-model variance vs between-seed spread"
            " vs both;")
        say("   'confident': rows whose own variance is at or below that seed's median, where within-model"
            " variance is blind by construction")
        say(f"{'cond':8s} {'own':>6s} {'between':>8s} {'both':>6s} | {'conf own':>8s} {'conf btw':>8s} "
            f"{'n_fail':>6s} | ensemble failures: {'within':>6s} {'between':>8s} {'total':>6s}")
        for c in args.conds:
            sc = s[s["cond"] == c].copy()
            ec = e[e["cond"] == c].set_index("image")
            sc["between"] = sc["image"].map(ec["unc_between"])
            sc["both"] = sc["img_unc"] + sc["between"]
            a_own, a_b, a_t = (rank_auroc(sc[k], sc["fail"]) for k in ("img_unc", "between", "both"))
            conf = sc[sc["img_unc"] <= sc.groupby("seed")["img_unc"].transform("median")]
            c_own, c_b = rank_auroc(conf["img_unc"], conf["fail"]), rank_auroc(conf["between"], conf["fail"])
            ew, eb, et = (rank_auroc(ec[k], ec["fail"]) for k in ("unc_within", "unc_between", "unc_total"))
            say(f"{c:8s} {a_own:6.3f} {a_b:8.3f} {a_t:6.3f} | {c_own:8.3f} {c_b:8.3f} {int(conf['fail'].sum()):6d} | "
                f"                   {ew:6.3f} {eb:8.3f} {et:6.3f}")

        say("\n4. pixel level, ensemble at its threshold: error AUROC of within / between / total variance, and the"
            " same at matched distance to the predicted contour (strat); distance alone for reference")
        say(f"{'cond':8s} {'within':>7s} {'between':>8s} {'total':>7s} | {'w strat':>7s} {'b strat':>7s} "
            f"{'t strat':>7s} | {'distance':>8s}")
        for c in args.conds:
            ec = e[e["cond"] == c]
            say(f"{c:8s} {ec.w_auroc.mean():7.3f} {ec.b_auroc.mean():8.3f} {ec.var_auroc.mean():7.3f} | "
                f"{ec.w_auroc_strat.mean():7.3f} {ec.b_auroc_strat.mean():7.3f} {ec.var_auroc_strat.mean():7.3f} | "
                f"{ec.dist_auroc.mean():8.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "ens_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {os.path.join(args.out_dir, 'ens_summary.txt')} and ens_<split>_best.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed ensembles for ISIC 2018 / PH2 from saved SDF maps")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("score", help="ensemble one condition on one split from saved maps")
    p.add_argument("--config", required=True, help="training config (for general.data_path)")
    p.add_argument("--split", choices=["val", "test", "ph2"], required=True)
    p.add_argument("--eval-dir", required=True, help="eval_isic.py output folder holding maps/<checkpoint>/")
    p.add_argument("--data-path", default=None)
    p.add_argument("--out", default=None, help="default: <eval-dir parent>/ens/<cond>_<split>")
    p.add_argument("--n-seeds", type=int, default=5, help="expected number of seeds (0 = any >= 2)")
    p.add_argument("--thresholds", nargs="+", type=float, default=THRESHOLDS)
    p.add_argument("--tol", type=float, default=2.0, help="boundary F1 tolerance in px (as eval_isic.py)")
    p.add_argument("--band", type=float, default=5)
    p.add_argument("--sdf-trunc", type=float, default=32.0)
    p.add_argument("--limit", type=int, default=None, help="only the first N images (for a quick check)")

    q = sub.add_parser("summarize", help="choose/apply ensemble thresholds and compare with single models")
    q.add_argument("--conds", nargs="+", default=["e1", "e1cont", "e2", "e3", "e3b"])
    q.add_argument("--splits", nargs="+", default=["val", "test", "ph2"])
    q.add_argument("--ens-root", default="runs/eval_isic/ens")
    q.add_argument("--single-csv", default="results/isic5_{split}_best.csv")
    q.add_argument("--thresholds-json", default="results/ens_thresholds.json")
    q.add_argument("--no-choose", dest="choose", action="store_false",
                   help="apply the saved thresholds instead of choosing them on validation")
    q.add_argument("--fail", type=float, default=0.5)
    q.add_argument("--out-dir", default="results")

    args = parser.parse_args()
    cmd_score(args) if args.cmd == "score" else cmd_summarize(args)
