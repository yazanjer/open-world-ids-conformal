"""Fig. 1: system architecture diagram (pipeline)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 8})
OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
C = {"data": "#dfe7ef", "model": "#e8e1d4", "conf": "#dde8dc", "adapt": "#efdcdc", "edge": "#4a4a4a"}

fig, ax = plt.subplots(figsize=(7.16, 3.6))
ax.set_xlim(0, 100); ax.set_ylim(-5, 46); ax.axis("off")


def box(x, y, w, h, text, col, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=col, ec=C["edge"], lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.1,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arr(x0, y0, x1, y1, txt=None, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["edge"], ls=ls, mutation_scale=8))
    if txt:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.0, txt, ha="center", va="bottom", fontsize=6.2, style="italic")

# row 1: offline open-world pipeline
box(0.5, 31, 13, 11, "Flow records\nCIC-IDS2017*\nCSE-CIC-IDS2018*\nUNSW-NB15\n(*improved)", C["data"])
box(17, 31, 14, 11, "Open-world split\nleave-k-families-out\ntrain | proper-cal\n| test (+unknown)", C["data"])
box(35, 31, 13, 11, "Preprocessor\nsigned log1p, z-score,\nclip, one-hot\n(fit on train only)", C["data"])
box(52, 35.5, 14, 7, "Closed-set models\nLightGBM, MLP", C["model"])
box(52, 26.5, 14, 7, "Novelty scorers\nkNN (input/emb.), AE,\nIForest, MSP, energy", C["model"])
box(70, 31, 13.5, 11, "Conformal layer\nmarginal / Mondrian\np-values; ECDF\ncombiner (mean | max)", C["conf"])
box(87, 31, 12.5, 11, "Decision\nknown class, or\nUNKNOWN if\np ≤ α", C["conf"], bold=False)
arr(13.8, 36.5, 16.7, 36.5); arr(31.3, 36.5, 34.7, 36.5)
arr(48.3, 38, 51.7, 39); arr(48.3, 35, 51.7, 30)
arr(66.3, 39, 69.7, 38); arr(66.3, 30, 69.7, 34)
arr(83.8, 36.5, 86.7, 36.5)

# row 2: stream adaptation loop
box(0.5, 4, 16, 13, "Temporal stream\n(day order)\nwindows of W flows", C["data"])
box(21, 4, 16, 13, "Prequential test\non window t\n(open-set decision)", C["conf"])
box(41.5, 4, 17, 13, "Flagged flows\n(p ≤ α)\nk-means clustering", C["adapt"])
box(63, 4, 16, 13, "Labelling budget B\nper window: centroid\n+ random queries;\nlabel propagation", C["adapt"])
box(83.5, 4, 16, 13, "Model update\nretrain classifier,\nrefresh kNN reference\nand calibration", C["adapt"])
arr(16.8, 10.5, 20.7, 10.5); arr(37.3, 10.5, 41.2, 10.5); arr(58.8, 10.5, 62.7, 10.5)
arr(79.3, 10.5, 83.2, 10.5)
ax.annotate("", xy=(29, 3.7), xytext=(91.5, 3.7),
            arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["edge"], connectionstyle="arc3,rad=-0.12", mutation_scale=8))
ax.text(60, -2.6, "updated model serves window t+1", ha="center", fontsize=6.2, style="italic")
arr(93, 30.7, 93, 17.4, ls="--")
ax.text(94, 24, "same scorers and\nconformal layer", fontsize=6.2, style="italic", va="center")
ax.text(0.5, 44.5, "(a) Open-world evaluation (offline)", fontsize=7.5, fontweight="bold")
ax.text(0.5, 19.2, "(b) Drift-adaptive stream", fontsize=7.5, fontweight="bold")
fig.savefig(os.path.join(OUT, "fig1_architecture.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig1_architecture.pdf"), bbox_inches="tight")
