"""
Paper tables and figures from the result CSVs already in results/ (no GPU, no maps needed).

Tables (results/paper_tables.md and results/paper_tables.tex):
  1. ISIC 2018 test and PH2, 5 seeds: mean +- seed SD per condition (Dice, BF1, HD95, failure rate,
     image-level uncertainty AUROC for flagging failed images).
  2. Boundary losses vs E1-cont: difference, 95% CI over images, 95% CI over seeds and images (two-level
     bootstrap), seeds where the condition wins, seed-level t-test p.
  3. MoNuSeg test: connected components at threshold 0 and 0.05 vs marker-controlled watershed.
Figures (figures/paper/*.pdf and .png):
  fig_seed_effects   per-seed difference to E1-cont, Dice vs BF1, ISIC test and PH2
  fig_uncertainty    image-level variance vs Dice, and ROC for flagging failed images
  fig_watershed      MoNuSeg per-image AJI, connected components vs watershed, and merged-instance share

Usage: python make_paper_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stats_paired import bootstrap_ci, seed_level

RES, FIG = "results", os.path.join("figures", "paper")
CONDS = ["e1", "e1cont", "e2", "e3", "e3b"]
NAMES = {"e1": "E1 (base)", "e1cont": "E1-cont", "e2": "E2 uniform", "e3": "E3 variance", "e3b": "E3b entropy"}
COLORS = {"e2": "#257de0", "e3": "#f47230", "e3b": "#00b894"}  # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SPLITS = {"test": "ISIC 2018 test (n=1000)", "ph2": "PH2 (n=200, external)"}
WS = "ws_s0.04_h0.05"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def load(split):
    d = pd.read_csv(os.path.join(RES, f"isic5_{split}_best.csv"))
    d["seed"] = d["ckpt"].str.extract(r"seed(\d+)")[0].astype(int)
    # lowest-contrast decile of this split (lesion-vs-skin CIE76 Delta E), as in summarize_isic.py
    d["hard"] = d["contrast"] <= d.drop_duplicates("image")["contrast"].quantile(0.1)
    d["tj"] = np.where(d["iou"] >= 0.65, d["iou"], 0.0)  # ISIC challenge thresholded Jaccard
    return d


def auroc(score, label):
    """Rank AUROC (ties averaged); NaN if one class is missing."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(score).rank().values
    return (ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def per_seed(d):
    rows = []
    for (c, s), g in d.groupby(["eval", "seed"]):
        rows.append({"cond": c, "seed": s, "dice": g.dice.mean(), "bf1": g.bf1.mean(), "hd95": g.hd95.mean(),
                     "fail": g.fail.mean(), "unc_auroc": auroc(g.img_unc, g.fail),
                     "hard": g.dice[g.hard].mean(), "tj": g.tj.mean()})
    return pd.DataFrame(rows)


def diff_stats(d, a, b, m):
    """Per-image CI (seed-averaged images) and the two-level seed x image CI, as in stats_paired.py."""
    S = {c: d[d["eval"] == c].pivot_table(index="seed", columns="image", values=m) for c in (a, b)}
    seeds = sorted(set(S[a].index) & set(S[b].index))
    imgs = sorted(set(S[a].columns) & set(S[b].columns))
    D = S[a].loc[seeds, imgs].values - S[b].loc[seeds, imgs].values
    img_d = np.nanmean(D, axis=0)
    img_d = img_d[~np.isnan(img_d)]
    ps, p_seed, (hlo, hhi) = seed_level(D)
    lo, hi = bootstrap_ci(img_d)
    wins = (ps < 0) if m in ("hd95", "fail") else (ps > 0)
    return {"diff": img_d.mean(), "ci_img": (lo, hi), "ci_seed": (hlo, hhi), "wins": int(wins.sum()),
            "n_seeds": len(ps), "p_seed": p_seed, "per_seed": ps}


# ---------------------------------------------------------------- tables
def table_main(data, md, tex):
    md.append("## Table 1. ISIC 2018 test and PH2: mean ± SD over 5 seeds\n")
    md.append("Threshold per condition chosen on ISIC validation and applied unchanged. Fail = share of images "
              "with Dice < 0.5. Unc. AUROC = how well the image's mean per-pixel sample variance flags failed "
              "images (per seed, then averaged).\n")
    cols = [("dice", "Dice ↑", 3), ("bf1", "BF1 ↑", 3), ("hd95", "HD95 ↓", 1), ("fail", "Fail % ↓", 1),
            ("hard", "Dice low-contrast 10% ↑", 3), ("unc_auroc", "Unc. AUROC ↑", 2)]
    hdr = "| Split | Condition | " + " | ".join(c[1] for c in cols) + " |"
    md += [hdr, "|" + "---|" * (len(cols) + 2)]
    tex += [r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
            "Split & Condition & " + " & ".join(c[1].replace("↑", r"$\uparrow$").replace("↓", r"$\downarrow$")
                                                .replace("%", r"\%") for c in cols) + r" \\", r"\midrule"]
    for split, d in data.items():
        ps = per_seed(d)
        best = {m: (ps.groupby("cond")[m].mean().idxmin() if m in ("hd95", "fail")
                    else ps.groupby("cond")[m].mean().idxmax()) for m, _, _ in cols}
        for i, c in enumerate(CONDS):
            g = ps[ps.cond == c]
            cells_md, cells_tex = [], []
            for m, _, k in cols:
                scale = 100 if m == "fail" else 1
                mu, sd = g[m].mean() * scale, g[m].std(ddof=1) * scale
                txt = f"{mu:.{k}f} ± {sd:.{k}f}"
                cells_md.append(f"**{txt}**" if best[m] == c else txt)
                t = f"{mu:.{k}f}" + r"{\scriptsize$\pm$" + f"{sd:.{k}f}" + "}"
                cells_tex.append(r"\textbf{" + t + "}" if best[m] == c else t)
            lab = SPLITS[split].split(" (")[0] if i == 0 else ""
            md.append(f"| {lab} | {NAMES[c]} | " + " | ".join(cells_md) + " |")
            tex.append(f"{lab} & {NAMES[c]} & " + " & ".join(cells_tex) + r" \\")
        tex.append(r"\midrule" if split != list(data)[-1] else r"\bottomrule")
    tex += [r"\end{tabular}", ""]
    md.append("")


def table_diffs(data, md, tex):
    md.append("## Table 2. Boundary losses minus E1-cont (same E1 starting checkpoints and training budget)\n")
    md.append("CI img = 95% bootstrap CI over images (models held fixed). CI seed = two-level bootstrap over "
              "seeds and images (training run treated as random). Wins = seeds where the condition is better. "
              "p seed = paired t-test over the 5 per-seed means (uncorrected).\n")
    md += ["| Split | Comparison | Metric | Δ | CI img | CI seed | Wins | p seed |", "|---|---|---|---|---|---|---|---|"]
    tex += [r"\begin{tabular}{lllrccrr}", r"\toprule",
            r"Split & Comparison & Metric & $\Delta$ & CI (images) & CI (seeds$\times$images) & Wins & $p_\mathrm{seed}$ \\",
            r"\midrule"]
    for split, d in data.items():
        for i, c in enumerate(["e2", "e3", "e3b"]):
            for j, m in enumerate(["dice", "bf1"]):
                r = diff_stats(d, c, "e1cont", m)
                img = f"[{r['ci_img'][0]:+.3f}, {r['ci_img'][1]:+.3f}]"
                sd = f"[{r['ci_seed'][0]:+.3f}, {r['ci_seed'][1]:+.3f}]"
                excl = r["ci_seed"][0] > 0 or r["ci_seed"][1] < 0
                lab = SPLITS[split].split(" (")[0] if i == 0 and j == 0 else ""
                comp = f"{NAMES[c]} − E1-cont" if j == 0 else ""
                md.append(f"| {lab} | {comp} | {m.upper() if m == 'bf1' else 'Dice'} | {r['diff']:+.4f} | {img} | "
                          f"{'**' + sd + '**' if excl else sd} | {r['wins']}/{r['n_seeds']} | {r['p_seed']:.3f} |")
                sd_t = (r"\textbf{" + sd + "}") if excl else sd
                tex.append(f"{lab} & {comp.replace('−', '$-$')} & {'BF1' if m == 'bf1' else 'Dice'} & "
                           f"{r['diff']:+.4f} & {img} & {sd_t} & {r['wins']}/{r['n_seeds']} & {r['p_seed']:.3f}" + r" \\")
        tex.append(r"\midrule" if split != list(data)[-1] else r"\bottomrule")
    tex += [r"\end{tabular}", ""]
    md.append("\nBold seed CI = excludes 0.\n")


def table_watershed(md, tex):
    d = pd.read_csv(os.path.join(RES, "ws_test.csv"))
    md.append("## Table 3. MoNuSeg test (14 images, 2 seeds): instance decoding of the same predicted SDF\n")
    md.append("CC = connected components of {SDF ≤ t}. Watershed = marker-controlled watershed, seeds SDF ≤ −0.04, "
              "h-minima 0.05, foreground SDF ≤ 0.05; settings chosen on validation. Merged = share of GT nuclei "
              "whose best-overlapping predicted instance is also the best overlap of another GT nucleus.\n")
    md += ["| Condition | Decoding | Dice | AJI | Merged % | # instances |", "|---|---|---|---|---|---|"]
    tex += [r"\begin{tabular}{llcccc}", r"\toprule", r"Condition & Decoding & Dice & AJI & Merged (\%) & \# inst. \\",
            r"\midrule"]
    for c in ["e1cont", "e2", "e3", "e3b"]:
        rows = [("CC, t = 0", d[(d["eval"] == c) & (d.thresh == 0.0)]),
                ("CC, t = 0.05", d[(d["eval"] == c) & (d.thresh == 0.05)]),
                ("Watershed", d[(d["eval"] == f"{c}_{WS}") & (d.thresh == 0.05)])]
        for i, (name, g) in enumerate(rows):
            g = g.groupby("image")[["dice", "aji", "merged_frac", "n_pred"]].mean()
            cells = [f"{g.dice.mean():.3f}", f"{g.aji.mean():.3f}", f"{100 * g.merged_frac.mean():.1f}",
                     f"{g.n_pred.mean():.0f}"]
            lab = NAMES[c] if i == 0 else ""
            bold = name == "Watershed"
            md.append(f"| {lab} | {name} | " + " | ".join(f"**{x}**" if bold and k == 1 else x
                                                          for k, x in enumerate(cells)) + " |")
            tex.append(f"{lab} & {name.replace('t = ', '$t=$')} & " +
                       " & ".join(r"\textbf{" + x + "}" if bold and k == 1 else x for k, x in enumerate(cells)) + r" \\")
        tex.append(r"\midrule" if c != "e3b" else r"\bottomrule")
    tex += [r"\end{tabular}", ""]
    md.append("")


# ---------------------------------------------------------------- figures
def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig_seed_effects(data):
    """Rows: Dice, BF1. Columns: splits. Per condition: 5 seed differences (dots) and the mean with the
    two-level seed x image 95% CI. The point: BF1 sits above zero for every seed, Dice straddles it."""
    conds = ["e2", "e3", "e3b"]
    fig, axes = plt.subplots(2, len(data), figsize=(6.6, 4.2), sharey="row")
    rng = np.random.default_rng(0)
    wins_lab = []
    for col, (split, d) in enumerate(data.items()):
        for row, m in enumerate(["dice", "bf1"]):
            ax = axes[row, col]
            ax.axhline(0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
            for x, c in enumerate(conds):
                r = diff_stats(d, c, "e1cont", m)
                jit = rng.uniform(-0.12, 0.12, len(r["per_seed"]))
                ax.scatter(x + jit - 0.12, r["per_seed"], s=16, facecolor="white", edgecolor=COLORS[c], lw=1.2,
                           zorder=3)
                lo, hi = r["ci_seed"]
                ax.errorbar(x + 0.18, r["diff"], yerr=[[r["diff"] - lo], [hi - r["diff"]]], fmt="D", ms=5,
                            color=COLORS[c], mec="white", mew=1.0, elinewidth=2, capsize=0, zorder=4)
                wins_lab.append((ax, x, f"{r['wins']}/{r['n_seeds']} seeds"))
            ax.set_xticks(range(len(conds)))
            ax.set_xticklabels([NAMES[c] for c in conds] if row == 1 else [])
            ax.set_xlim(-0.6, len(conds) - 0.4)
            ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(SPLITS[split], color=INK, pad=12)
            if col == 0:
                ax.set_ylabel(("Δ Dice" if m == "dice" else "Δ BF1") + " vs E1-cont")
    for row in range(2):  # headroom above the data for the win counts, so they never sit on a dot
        lo, hi = axes[row, 0].get_ylim()
        axes[row, 0].set_ylim(lo, hi + 0.16 * (hi - lo))
    for ax, x, t in wins_lab:
        ax.annotate(t, (x, 0.985), xycoords=("data", "axes fraction"), ha="center", va="top", color=INK2,
                    fontsize=7)
    fig.text(0.5, -0.04, "Circles: the 5 seeds (each paired with the E1-cont run from the same E1 checkpoint).  "
             "Diamond: mean, bar: 95% CI over seeds and images.  x/5: seeds better than E1-cont.",
             ha="center", color=INK2, fontsize=7)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig_seed_effects")


def fig_uncertainty(data, cond="e2"):
    """Left: image-level variance vs Dice on ISIC test (all seeds); failed images (Dice < 0.5) sit at high
    variance. Right: ROC for flagging failed images, test and PH2, pooled over seeds."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    d = data["test"][lambda x: x["eval"] == cond]
    ok = d.dice >= 0.5
    a1.scatter(d.img_unc[ok], d.dice[ok], s=5, color="#9c9c9c", alpha=0.35, lw=0, label="Dice ≥ 0.5")
    a1.scatter(d.img_unc[~ok], d.dice[~ok], s=6, color=COLORS["e3"], alpha=0.6, lw=0, label="failed (Dice < 0.5)")
    a1.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
    a1.set_xscale("log")
    a1.set_xlabel("image mean of per-pixel sample variance (log)")
    a1.set_ylabel("Dice")
    a1.set_title(f"{NAMES[cond]}, ISIC 2018 test, 5 seeds", color=INK)
    a1.legend(loc="lower left", fontsize=7, markerscale=2, handletextpad=0.2)
    styles = {"test": (COLORS["e2"], "-"), "ph2": (COLORS["e3b"], "--")}
    for split, dd in data.items():
        g = dd[dd["eval"] == cond]
        y, s = g.fail.values.astype(bool), g.img_unc.values
        order = np.argsort(-s)
        tpr = np.concatenate([[0], np.cumsum(y[order]) / y.sum()])
        fpr = np.concatenate([[0], np.cumsum(~y[order]) / (~y).sum()])
        aucs = [auroc(gs.img_unc, gs.fail) for _, gs in g.groupby("seed")]
        col, ls = styles[split]
        a2.plot(fpr, tpr, color=col, lw=2, ls=ls,
                label=f"{'ISIC test' if split == 'test' else 'PH2'}  {np.mean(aucs):.2f} ± {np.std(aucs, ddof=1):.2f}")
    a2.plot([0, 1], [0, 1], color=GRID, lw=1)
    a2.set_xlabel("false-positive rate")
    a2.set_ylabel("failed images flagged (TPR)")
    a2.set_title("flagging failed images by variance", color=INK)
    a2.legend(loc="lower right", fontsize=7, title="AUROC (5 seeds)", title_fontsize=7, handlelength=1.8,
              borderaxespad=0.2)
    a2.set_aspect("equal")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_uncertainty")


def fig_watershed():
    """MoNuSeg test, E1-cont: per-image AJI and merged share, CC at t=0 vs watershed (mean of 2 seeds)."""
    d = pd.read_csv(os.path.join(RES, "ws_test.csv"))
    cc = d[(d["eval"] == "e1cont") & (d.thresh == 0.0)].groupby("image")[["aji", "merged_frac"]].mean()
    ws = d[(d["eval"] == f"e1cont_{WS}") & (d.thresh == 0.05)].groupby("image")[["aji", "merged_frac"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.6))
    for ax, m, lab in [(axes[0], "aji", "AJI ↑"), (axes[1], "merged_frac", "merged GT nuclei (%) ↓")]:
        scale = 100 if m == "merged_frac" else 1
        a, b = cc[m] * scale, ws.loc[cc.index, m] * scale
        for y0, y1 in zip(a, b):
            ax.plot([0, 1], [y0, y1], color="#c4c4c4", lw=0.9, zorder=1)
        ax.scatter(np.zeros(len(a)), a, s=14, color="#9c9c9c", zorder=2)
        ax.scatter(np.ones(len(b)), b, s=14, color=COLORS["e2"], zorder=2)
        for x, v in [(0, a.mean()), (1, b.mean())]:
            ax.plot([x - 0.18, x + 0.18], [v, v], color=INK, lw=2, zorder=3)
            ax.annotate(f"{v:.3f}" if scale == 1 else f"{v:.1f}", (x + 0.22 if x else x - 0.22, v),
                        ha="left" if x else "right", va="center", fontsize=7, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CC, t = 0", "watershed"])
        ax.set_xlim(-0.6, 1.6)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(lab)
    fig.suptitle("MoNuSeg test, E1-cont: same SDF, two decodings (14 images, mean of 2 seeds)",
                 color=INK, fontsize=8.5, y=1.02)
    fig.tight_layout(w_pad=2)
    save(fig, "fig_watershed")


# ---------------------------------------------------------------- 4-page report versions (IEEE two-column)
def fig_report_seed(data):
    """Full-width strip: Delta Dice and Delta BF1 vs E1-cont per seed, ISIC test and PH2 (1 x 4 panels)."""
    conds, short = ["e2", "e3", "e3b"], {"e2": "E2", "e3": "E3", "e3b": "E3b"}
    panels = [("dice", "test"), ("dice", "ph2"), ("bf1", "test"), ("bf1", "ph2")]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.95))
    rng = np.random.default_rng(0)
    for ax, (m, split) in zip(axes, panels):
        d = data[split]
        ax.axhline(0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for x, c in enumerate(conds):
            r = diff_stats(d, c, "e1cont", m)
            ax.scatter(x - 0.13 + rng.uniform(-0.08, 0.08, len(r["per_seed"])), r["per_seed"], s=11,
                       facecolor="white", edgecolor=COLORS[c], lw=1.0, zorder=3)
            lo, hi = r["ci_seed"]
            ax.errorbar(x + 0.15, r["diff"], yerr=[[r["diff"] - lo], [hi - r["diff"]]], fmt="D", ms=4,
                        color=COLORS[c], mec="white", mew=0.8, elinewidth=1.8, capsize=0, zorder=4)
            ax.annotate(f"{r['wins']}/5", (x, 0.99), xycoords=("data", "axes fraction"), ha="center", va="top",
                        color=INK2, fontsize=6.5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.15 * (hi - lo))
        ax.set_xticks(range(3))
        ax.set_xticklabels([short[c] for c in conds])
        ax.set_xlim(-0.55, 2.45)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{'Δ Dice' if m == 'dice' else 'Δ BF1'}, {'ISIC test' if split == 'test' else 'PH2'}",
                     color=INK, fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout(w_pad=1.0)
    save(fig, "report_seed")


def fig_report_unc(data, cond="e2"):
    """Column width: variance vs Dice on ISIC test (left) and ROC for flagging failures (right)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.75))
    d = data["test"][lambda x: x["eval"] == cond]
    ok = d.dice >= 0.5
    a1.scatter(d.img_unc[ok], d.dice[ok], s=1.5, color="#9c9c9c", alpha=0.35, lw=0, rasterized=True)
    a1.scatter(d.img_unc[~ok], d.dice[~ok], s=2, color=COLORS["e3"], alpha=0.6, lw=0, rasterized=True)
    a1.axhline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
    a1.set_xscale("log")
    a1.set_xlabel("image variance (log)", fontsize=7)
    a1.set_ylabel("Dice", fontsize=7)
    styles = {"test": (COLORS["e2"], "-"), "ph2": (COLORS["e3b"], "--")}
    for split, dd in data.items():
        g = dd[dd["eval"] == cond]
        y, sc = g.fail.values.astype(bool), g.img_unc.values
        o = np.argsort(-sc)
        tpr = np.concatenate([[0], np.cumsum(y[o]) / y.sum()])
        fpr = np.concatenate([[0], np.cumsum(~y[o]) / (~y).sum()])
        aucs = [auroc(gs.img_unc, gs.fail) for _, gs in g.groupby("seed")]
        col, ls = styles[split]
        a2.plot(fpr, tpr, color=col, lw=1.5, ls=ls, label=f"{'ISIC' if split == 'test' else 'PH2'} {np.mean(aucs):.2f}")
    a2.plot([0, 1], [0, 1], color=GRID, lw=0.8)
    a2.set_xlabel("FPR", fontsize=7)
    a2.set_ylabel("TPR (failures)", fontsize=7)
    a2.legend(loc="lower right", fontsize=6, title="AUROC", title_fontsize=6, handlelength=1.5, borderaxespad=0.1)
    for ax in (a1, a2):
        ax.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, "report_unc")


def fig_report_ws():
    """Column width: MoNuSeg per-image AJI and merged share, CC t=0 vs watershed (E1-cont, mean of 2 seeds)."""
    d = pd.read_csv(os.path.join(RES, "ws_test.csv"))
    cc = d[(d["eval"] == "e1cont") & (d.thresh == 0.0)].groupby("image")[["aji", "merged_frac"]].mean()
    ws = d[(d["eval"] == f"e1cont_{WS}") & (d.thresh == 0.05)].groupby("image")[["aji", "merged_frac"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6))
    for ax, m, lab in [(axes[0], "aji", "AJI"), (axes[1], "merged_frac", "merged nuclei (%)")]:
        k = 100 if m == "merged_frac" else 1
        a, b = cc[m] * k, ws.loc[cc.index, m] * k
        for y0, y1 in zip(a, b):
            ax.plot([0, 1], [y0, y1], color="#c4c4c4", lw=0.7, zorder=1)
        ax.scatter(np.zeros(len(a)), a, s=7, color="#9c9c9c", zorder=2)
        ax.scatter(np.ones(len(b)), b, s=7, color=COLORS["e2"], zorder=2)
        for x, v in [(0, a.mean()), (1, b.mean())]:
            ax.plot([x - 0.18, x + 0.18], [v, v], color=INK, lw=1.6, zorder=3)
            ax.annotate(f"{v:.3f}" if k == 1 else f"{v:.1f}", (x + 0.22 if x else x - 0.22, v),
                        ha="left" if x else "right", va="center", fontsize=6.5, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CC, t=0", "watershed"], fontsize=7)
        ax.set_xlim(-0.75, 1.75)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(lab, fontsize=7)
        ax.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, "report_ws")


def report_tables(data):
    """LaTeX bodies for the report: ISIC main table (table*) and MoNuSeg decoding table (column width)."""
    out = ["% generated by make_paper_figures.py (report_tables); needs booktabs", ""]
    cols = [("dice", 3), ("bf1", 3), ("hd95", 1), ("fail", 1), ("hard", 3), ("tj", 3), ("unc_auroc", 2)]
    out += [r"\begin{tabular}{llccccccc}", r"\toprule",
            r" & & Dice $\uparrow$ & BF1 $\uparrow$ & HD95 $\downarrow$ & Fail (\%) $\downarrow$ & "
            r"Dice, low-contr.\ 10\% $\uparrow$ & TJ $\uparrow$ & Unc.\ AUROC $\uparrow$ \\", r"\midrule"]
    for split, d in data.items():
        ps = per_seed(d)
        means = ps.groupby("cond").mean(numeric_only=True)
        for i, c in enumerate(CONDS):
            g = ps[ps.cond == c]
            cells = []
            for m, k in cols:
                sc = 100 if m == "fail" else 1
                mu, sd = g[m].mean() * sc, g[m].std(ddof=1) * sc
                best = (means[m].idxmin() if m in ("hd95", "fail") else means[m].idxmax()) == c
                t = f"{mu:.{k}f}" + r"{\tiny$\pm$" + f"{sd:.{k}f}" + "}"
                cells.append(r"\textbf{" + t + "}" if best else t)
            lab = (r"\multirow{5}{*}{\rotatebox{90}{" + ("ISIC test" if split == "test" else "PH2") + "}}") if i == 0 else ""
            out.append(f"{lab} & {NAMES[c]} & " + " & ".join(cells) + r" \\")
        out.append(r"\midrule" if split == "test" else r"\bottomrule")
    out += [r"\end{tabular}", "", "% ---- MoNuSeg", ""]
    d = pd.read_csv(os.path.join(RES, "ws_test.csv"))
    out += [r"\begin{tabular}{lcccc}", r"\toprule",
            r" & \multicolumn{3}{c}{AJI $\uparrow$} & Merged (\%) $\downarrow$ \\ \cmidrule(lr){2-4}\cmidrule(lr){5-5}",
            r" & CC $t{=}0$ & CC $t{=}0.05$ & Watershed & CC $t{=}0$ $\to$ WS \\", r"\midrule"]
    for c in ["e1cont", "e2", "e3", "e3b"]:
        g0 = d[(d["eval"] == c) & (d.thresh == 0.0)].groupby("image")[["aji", "merged_frac"]].mean()
        g5 = d[(d["eval"] == c) & (d.thresh == 0.05)].groupby("image")[["aji"]].mean()
        gw = d[(d["eval"] == f"{c}_{WS}") & (d.thresh == 0.05)].groupby("image")[["aji", "merged_frac"]].mean()
        out.append(f"{NAMES[c]} & {g0.aji.mean():.3f} & {g5.aji.mean():.3f} & \\textbf{{{gw.aji.mean():.3f}}} & "
                   f"{100 * g0.merged_frac.mean():.0f} $\\to$ {100 * gw.merged_frac.mean():.0f}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    with open(os.path.join(RES, "report_tables.tex"), "w") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    data = {s: load(s) for s in SPLITS}
    md, tex = ["# Paper tables (generated by make_paper_figures.py)\n"], ["% generated by make_paper_figures.py",
                                                                         r"% needs \usepackage{booktabs}", ""]
    table_main(data, md, tex)
    table_diffs(data, md, tex)
    table_watershed(md, tex)
    with open(os.path.join(RES, "paper_tables.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(RES, "paper_tables.tex"), "w") as f:
        f.write("\n".join(tex))
    fig_seed_effects(data)
    fig_uncertainty(data)
    fig_watershed()
    fig_report_seed(data)
    fig_report_unc(data)
    fig_report_ws()
    report_tables(data)
    print("wrote results/paper_tables.md, results/paper_tables.tex and figures/paper/")
