"""
Paired per-image comparison of conditions, from the per-image CSV written by eval_thresholds.py.

Each image is scored under every condition, so conditions are compared image by image: for every image the
metric is first averaged over seeds, then the per-image differences (condition - baseline) are tested with
an exact paired sign-flip permutation test on the mean difference (no scipy needed). Reported per row:
mean difference, 95% bootstrap CI over images, number of images where the condition is better, p-value,
and a Holm-adjusted p-value over all rows of the run (for the multiple comparisons).

--seed-level adds a test over training runs as well. The image test treats the trained models as fixed: it asks
whether these particular models differ, not whether the training method helps. Seeds are paired across conditions
(seed s of every condition starts from the same E1 checkpoint), so per seed the mean difference over images is
taken and added: seeds where the condition wins, a paired t-test over seeds (p_seed, Holm-adjusted separately as
p_seed_holm), and a two-level bootstrap CI (resample seeds, then images within each seed; hb_lo, hb_hi). With n
seeds the t-test has n-1 degrees of freedom; an exact sign-flip test over 5 seeds could not go below p = 0.0625.

Usage:
    python stats_paired.py runs/eval/test_thresholds.csv --thresholds 0.0 0.05
    python stats_paired.py runs/eval/final_val_thresholds.csv --thresholds 0.0 0.05
"""
import argparse
import itertools
import re

import numpy as np
import pandas as pd

METRICS = ["dice", "hd95", "assd", "bf1", "aji", "var_auroc", "var_auroc_band", "dist_auroc", "dist_auroc_band",
           "var_auroc_strat", "fail"]
LOWER_IS_BETTER = {"hd95", "assd", "fail"}  # fail: share of seeds with Dice < 0.5 on the image (summarize_isic.py)


def condition(name):
    # final_e2_val -> e2, e1cont_val -> e1cont, e2 -> e2
    return re.sub(r"^final_|_val$", "", name)


def sign_flip_p(d, n_mc=200_000, seed=0):
    """Two-sided p-value of the mean paired difference under random sign flips (exact for n <= 20)."""
    d = np.asarray(d, float)
    n, obs = len(d), abs(d.mean())
    if n <= 20:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_mc, n))
    return float(np.mean(np.abs((signs * d).mean(1)) >= obs - 1e-12))


def bootstrap_ci(d, n_boot=10_000, seed=0):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    return np.percentile(d[idx].mean(1), [2.5, 97.5])


def seed_of(ckpt):
    m = re.search(r"seed(\d+)", str(ckpt))
    return int(m.group(1)) if m else -1


def seed_level(D, n_boot=10_000, seed=0):
    """D: seeds x images matrix of paired differences (NaN where a metric is undefined).
    Returns per-seed mean differences, t-test p over seeds and a two-level bootstrap 95% CI."""
    from scipy import stats
    per_seed = np.nanmean(D, axis=1)
    p = float(stats.ttest_1samp(per_seed, 0.0).pvalue) if len(per_seed) > 1 else np.nan
    rng = np.random.default_rng(seed)
    S, N = D.shape
    boots = np.empty(n_boot)
    for b in range(n_boot):
        rows = D[rng.integers(0, S, S)]
        boots[b] = np.nanmean(rows[np.arange(S)[:, None], rng.integers(0, N, (S, N))])
    return per_seed, p, np.percentile(boots, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="per-image CSV from eval_thresholds.py (--out)")
    parser.add_argument("--baseline", default="e1cont")
    parser.add_argument("--compare", nargs="+", default=["e2:e1cont", "e3:e1cont", "e3b:e1cont", "e3:e2", "e3b:e2"],
                        help="condition:reference pairs")
    parser.add_argument("--thresholds", nargs="+", type=float, default=None, help="default: all in the CSV")
    parser.add_argument("--metrics", nargs="+", default=None, help="default: all known metrics in the CSV")
    parser.add_argument("--seed-level", action="store_true", help="also test over training runs (seeds)")
    parser.add_argument("--out", default=None, help="optional CSV for the table")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df["cond"] = df["eval"].map(condition)
    args.metrics = args.metrics or [m for m in METRICS if m in df.columns]
    if args.thresholds is not None:
        df = df[np.isclose(df["thresh"].values[:, None], np.array(args.thresholds)[None]).any(1)]
    # per image: mean over seeds (checkpoints) of each condition
    per_img = df.groupby(["cond", "thresh", "image"])[args.metrics].mean()
    if args.seed_level:
        df["seed"] = df["ckpt"].map(seed_of)
        per_seed_img = df.groupby(["cond", "thresh", "seed", "image"])[args.metrics].mean()

    rows = []
    for pair in args.compare:
        a, b = pair.split(":")
        for thr in sorted(df["thresh"].unique()):
            try:
                A, B = per_img.loc[(a, thr)], per_img.loc[(b, thr)]
            except KeyError:
                continue
            for m in args.metrics:
                both = pd.concat([A[m], B[m]], axis=1, keys=["a", "b"]).dropna()
                d = (both["a"] - both["b"]).values
                if len(d) == 0:
                    continue
                better = (d < 0) if m in LOWER_IS_BETTER else (d > 0)
                lo, hi = bootstrap_ci(d)
                row = {"comparison": f"{a} - {b}", "thresh": thr, "metric": m,
                       "ref_mean": both["b"].mean(), "diff": d.mean(), "ci_lo": lo, "ci_hi": hi,
                       "better": f"{better.sum()}/{len(d)}", "p": sign_flip_p(d)}
                if args.seed_level:
                    SA = per_seed_img.loc[(a, thr), m].unstack("image")
                    SB = per_seed_img.loc[(b, thr), m].unstack("image")
                    seeds = sorted(set(SA.index) & set(SB.index))
                    imgs = sorted(set(SA.columns) & set(SB.columns))
                    if set(SA.index) != set(SB.index):
                        print(f"warning: {a} vs {b}: seeds differ ({sorted(SA.index)} vs {sorted(SB.index)}); "
                              f"using the shared ones {seeds}")
                    D = SA.loc[seeds, imgs].values - SB.loc[seeds, imgs].values
                    ps, p_seed, (hlo, hhi) = seed_level(D)
                    wins = (ps < 0) if m in LOWER_IS_BETTER else (ps > 0)
                    row.update({"seeds_better": f"{wins.sum()}/{len(ps)}", "p_seed": p_seed,
                                "hb_lo": hlo, "hb_hi": hhi})
                rows.append(row)
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"].values)
    res["sig"] = np.where(res["p_holm"] < 0.05, "*", np.where(res["p"] < 0.05, "(*)", ""))
    if args.seed_level:
        res["p_seed_holm"] = holm(res["p_seed"].fillna(1.0).values)
        res["sig_seed"] = np.where(res["p_seed_holm"] < 0.05, "*", np.where(res["p_seed"] < 0.05, "(*)", ""))
    with pd.option_context("display.width", 260, "display.max_rows", None, "display.precision", 4):
        for comp, g in res.groupby("comparison", sort=False):
            print(f"\n=== {comp} ===")
            print(g.drop(columns="comparison").to_string(index=False))
    print("\n* = significant after Holm correction over all rows; (*) = p < 0.05 uncorrected only."
          "\nbetter = images where the first condition wins (lower is better for hd95/assd).")
    if args.seed_level:
        print("seeds_better / p_seed / hb_lo-hb_hi: over training runs (t-test over per-seed means; two-level "
              "bootstrap over seeds and images); sig_seed uses Holm over p_seed.")
    if args.out:
        res.to_csv(args.out, index=False)
        print(f"wrote {args.out}")
