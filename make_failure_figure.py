"""
Compact ISIC failure figure for the report, cropped from figures/isic_e1_val_worst.png (diagnose_isic.py:
E1, ISIC validation, first checkpoint; green = ground truth, red = prediction). Row 1: image with contours,
row 2: sample variance. Writes figures/paper/report_failures.{pdf,png}.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SRC = "figures/isic_e1_val_worst.png"
COLS = {"image": (29, 256), "variance": (554, 781)}  # panel x-ranges in the source figure
ROWS = [(42, 268), (311, 537), (580, 806), (849, 1075), (1118, 1344), (1386, 1613), (1655, 1882)]
PICK = [(4, "ruler / border\nDice 0.07"), (2, "wrong region\nDice 0.00"), (6, "dark core only\nDice 0.23"),
        (0, "near-invisible lesion\nDice 0.00")]

im = np.asarray(Image.open(SRC).convert("RGB"))
fig, axes = plt.subplots(2, len(PICK), figsize=(3.5, 1.95))
for j, (r, title) in enumerate(PICK):
    y0, y1 = ROWS[r]
    for i, key in enumerate(["image", "variance"]):
        x0, x1 = COLS[key]
        ax = axes[i, j]
        ax.imshow(im[y0:y1, x0:x1])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if i == 0:
            ax.set_title(title, fontsize=6, color="#191919", pad=2)
axes[0, 0].set_ylabel("image", fontsize=6.5)
axes[1, 0].set_ylabel("variance", fontsize=6.5)
fig.subplots_adjust(left=0.06, right=1, top=0.86, bottom=0, wspace=0.04, hspace=0.04)
for ext in ("pdf", "png"):
    fig.savefig(f"figures/paper/report_failures.{ext}", dpi=300, bbox_inches="tight")
print("wrote figures/paper/report_failures.pdf/.png")
