"""Framework flowchart of Paper 7 (black-and-white, IEEE style). Usage: python p7_arch.py OUT"""
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
OUT = sys.argv[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"], "mathtext.fontset": "stix", "savefig.dpi": 700, "savefig.bbox": "tight"})
# Methods: fig_framework.png
# 1. Flowchart of the study: data, features, models trained on identical splits, protocols and shared analysis.
fig, ax = plt.subplots(figsize=(7.1, 4.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, w, h, title=None, text=None, ls="-", lw=1.1, fs=8.2, tfs=10):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="black", lw=lw, ls=ls))
    if title: ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="center", fontsize=tfs)
    if text: ax.text(x + w / 2, y + h / 2 - (1.2 if title else 0), text, ha="center", va="center", fontsize=fs, linespacing=1.25)
def arr(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9))
DS, DT = (0, (5, 2.5)), (0, (1, 1.6))
# left column
box(1, 37, 29, 24, "Input data")
box(3, 47.5, 25, 8, text="Severson et al. [3]\n124 LFP/graphite cells\n3 batches, 69 policies", ls=DS, fs=7.8)
box(3, 38.5, 25, 8, text="First 100 cycles: Q$_k$(V),\ncapacity, resistance,\ncharge time, temperature", ls=DS, fs=7.8)
arr(15.5, 37, 15.5, 34.6)
box(1, 6, 29, 28.5, "Features and protocols")
box(3, 19.5, 25, 10, text="PACE inputs: v$_{100}$, γ,\nQ$_2$, R$_{min}$; baseline features\nof [3]; policy parameters", ls=DS, fs=7.8)
box(3, 7.5, 25, 10, text="Original split of [3];\nleave-one-batch-out;\npolicy-grouped CV; random CV", ls=DT, fs=7.4)
arr(15.5, 19.5, 15.5, 17.6)
# models
box(34, 31, 65, 30, "Models trained on identical splits")
box(36, 45, 30, 11, text="A. Elastic-net models of [3]\nvariance (1 feature), discharge (6),\nfull (9); internal 4-fold CV", fs=7.8)
box(67.5, 45, 29.5, 11, text="B. Kernel and tree models\nGPR (linear + RBF kernel);\nrandom forest, LightGBM (18 feat.)", fs=7.8)
box(36, 33, 30, 10.5, text="C. Curve-based deep model\n1-D CNN on ΔQ$_{100-10}$(V),\n250 points, 5 seeds", fs=7.8)
box(67.5, 33, 29.5, 10.5, text="D. PACE (proposed)\nridge on v$_{100}$, γ, Q$_2$, R$_{min}$;\nablations, conformal intervals", fs=7.8, lw=1.8)
# connector from left bottom to models
ax.plot([28, 32, 32], [12.5, 12.5, 46], color="black", lw=1.0); arr(32, 46, 33.6, 46)
# inference
box(34, 1, 65, 26.5, "Shared inference")
box(36, 3, 30, 19, text="Performance\nRMSE and MAPE per protocol,\nmean ± SD over 5 seeds;\noptimism: LOBO − random CV", ls=DT, fs=7.8)
box(67.5, 3, 29.5, 19, text="Statistics and diagnostics\npaired cell bootstrap, Holm;\nablation, early-cycle budget,\ntraining size, coefficients,\nconformal coverage, cost", ls=DT, fs=7.8)
arr(51, 31, 51, 27.7); arr(82, 31, 82, 27.7)
# legend
hs = [Line2D([], [], color="black", ls=DS, lw=1.2), Line2D([], [], color="black", ls="-", lw=1.2), Line2D([], [], color="black", ls=DT, lw=1.2)]
ax.legend(hs, ["Data", "Model", "Analysis"], loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=3, frameon=False, fontsize=9, handlelength=3, columnspacing=3)
fig.savefig(f"{OUT}/fig_framework.png"); print("ok")
