"""Figures for Paper 7 (blue IEEE palette, 700 dpi). Usage: python p7_figs.py DATA RES OUT"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, matplotlib.ticker
D, R, OUT = sys.argv[1:4]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8.5, "savefig.dpi": 700, "savefig.bbox": "tight", "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1.0, "axes.grid": True, "grid.color": "#dde7ef", "grid.linewidth": 0.4, "axes.axisbelow": True})
NAVY, BLUE, CYAN, LIGHT, PALE = "#002855", "#00629B", "#00B5E2", "#7FD4F0", "#cceff9"; ORANGE = "#E87722"; BC = {1: NAVY, 2: CYAN, 3: ORANGE}
CM = mc.LinearSegmentedColormap.from_list("ieee", [PALE, CYAN, BLUE, NAVY])
d = np.load(f"{D}/battery_compact.npz"); m = pd.read_csv(f"{D}/battery_meta.csv"); S, K, Q = d["summary"], list(d["summary_keys"]), d["Qdlin"]
ix = {k: i for i, k in enumerate(K)}; QD = S[:, ix["QD"]]; life = m.cycle_life.values; y = np.log10(life)
F = pd.read_csv(f"{R}/features.csv"); A = pd.read_csv(f"{R}/metrics.csv"); P = pd.read_csv(f"{R}/predictions.csv"); B = pd.read_csv(f"{R}/bootstrap.csv")
BU = pd.read_csv(f"{R}/budget.csv"); CO = pd.read_csv(f"{R}/coefficients.csv"); CF = pd.read_csv(f"{R}/conformal.csv")
V = np.linspace(3.6, 2.0, 1000)
MC = {"Variance [3]": "#9BD7EF", "Discharge [3]": "#00B5E2", "Full [3]": "#0083C1", "GPR": "#3E8EDE", "Random forest": "#F5B07A", "LightGBM": "#E87722", "1-D CNN": "#A0522D", "PACE": NAVY}
BASE = ["Variance [3]", "Discharge [3]", "Full [3]", "GPR", "Random forest", "LightGBM", "1-D CNN", "PACE"]
LAB = {"Variance [3]": "Variance", "Discharge [3]": "Discharge", "Full [3]": "Full", "GPR": "GPR", "Random forest": "Random forest", "LightGBM": "LightGBM", "1-D CNN": "1-D CNN", "PACE": "PACE"}
def save(fig, n): fig.savefig(f"{OUT}/{n}.png"); plt.close(fig)
# Methods: fig_data.png
# 1. Discharge capacity per cycle and cycle life of the 124 cells of Severson et al. after the authors' cleaning steps.
# 2. (a) capacity curves coloured by test batch; (b) distribution of cycle life per batch.
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(wspace=0.28))
for i in range(len(m)):
    q = QD[i]; ok = np.isfinite(q) & (q > 0.8) & (q < 1.2); ax[0].plot(np.arange(len(q))[ok], q[ok], color=BC[m.batch[i]], lw=0.45, alpha=0.7)
ax[0].axhline(0.88, color="black", ls="--", lw=0.8, label="End of life (0.88 Ah)")
ax[0].set_xlabel("Cycle number"); ax[0].set_ylabel("Discharge capacity (Ah)"); ax[0].set_ylim(0.85, 1.15); ax[0].set_xlim(0, 2300)
hb = [ax[0].plot([], [], color=BC[b], lw=1.5, label=f"Batch {b}")[0] for b in (1, 2, 3)]
h0, l0 = ax[0].get_legend_handles_labels(); ax[0].legend(h0[1:] + h0[:1], l0[1:] + l0[:1], loc="upper right", ncol=2, fontsize=6.6, handlelength=1.6, columnspacing=0.9); ax[0].set_title("(a) Capacity fade", loc="left", fontsize=8)
bins = np.logspace(np.log10(140), np.log10(2400), 22)
ax[1].hist([life[m.batch == b] for b in (1, 2, 3)], bins, color=[BC[1], BC[2], BC[3]], label=["Batch 1", "Batch 2", "Batch 3"], stacked=True, edgecolor="white", lw=0.4)
ax[1].set_xscale("log"); ax[1].set_xticks([200, 500, 1000, 2000], ["200", "500", "1000", "2000"]); ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[1].set_xlabel("Cycle life (cycles, log scale)"); ax[1].set_ylabel("Number of cells"); ax[1].legend(fontsize=7)
ax[1].set_title("(b) Cycle life", loc="left", fontsize=8); save(fig, "fig_data")
# Methods: fig_dq.png
# 1. ΔQ100−10(V) = Q100(V) − Q10(V) from the interpolated discharge curves of each cell, coloured by log cycle life.
# 2. (b) log10 variance of ΔQ against log10 cycle life per batch.
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.8), gridspec_kw=dict(wspace=0.3))
nrm = mc.Normalize(y.min(), y.max())
for i in np.argsort(-y):
    dq = Q[i, 99] - Q[i, 9]; ax[0].plot(V, dq, color=CM(nrm(y[i])), lw=0.5)
sm = plt.cm.ScalarMappable(norm=nrm, cmap=CM); cb = fig.colorbar(sm, ax=ax[0], pad=0.02); cb.set_label("log$_{10}$ cycle life", fontsize=7); cb.ax.tick_params(labelsize=6.5)
ax[0].set_xlim(3.5, 2.0); ax[0].set_ylim(-0.11, 0.02); ax[0].set_xlabel("Voltage (V)"); ax[0].set_ylabel("ΔQ$_{100-10}$(V) (Ah)"); ax[0].set_title("(a) Change of the discharge curve", loc="left", fontsize=8)
for b in (1, 2, 3):
    s = m.batch == b; ax[1].scatter(F.varDQ[s], y[s], s=14, color=BC[b], edgecolor="white", lw=0.3, label=f"Batch {b}")
ax[1].set_xlabel("log$_{10}$ Var[ΔQ$_{100-10}$(V)]"); ax[1].set_ylabel("log$_{10}$ cycle life"); ax[1].legend(fontsize=7)
ax[1].set_title(f"(b) Variance feature (r = {np.corrcoef(F.varDQ, y)[0, 1]:.2f})", loc="left", fontsize=8); save(fig, "fig_dq")
# Methods: fig_gamma.png
# 1. v_k = log10 Var[Q_k(V) − Q_10(V)] for cycles k = 20 to 100 against log10(k − 10) for four cells, with least-squares lines.
# 2. (b) fitted growth exponent γ against log10 cycle life, coloured by batch.
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(wspace=0.3))
ks = np.arange(19, 100); lk = np.log10(ks - 9.0); sel = [np.argmin(np.abs(life - t)) for t in (300, 550, 900, 1600)]
for c, col in zip(sel, [NAVY, "#0083C1", CYAN, ORANGE]):
    v = np.array([np.log10(np.nanvar(Q[c, k] - Q[c, 9])) for k in ks]); ok = np.isfinite(v); p = np.polyfit(lk[ok], v[ok], 1)
    ax[0].plot(lk, v, "o", ms=2.2, color=col, alpha=0.8); ax[0].plot(lk, np.polyval(p, lk), color=col, lw=1.2, label=f"life {int(life[c])}, γ = {p[0]:.2f}")
ax[0].set_xlabel("log$_{10}$(k − 10)"); ax[0].set_ylabel("v$_k$ = log$_{10}$ Var[Q$_k$ − Q$_{10}$]"); ax[0].set_ylim(-6.3, -0.9); ax[0].legend(fontsize=6.3, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.4); ax[0].set_title("(a) Growth of the ΔQ variance", loc="left", fontsize=8)
for b in (1, 2, 3):
    s = m.batch == b; ax[1].scatter(F.gam[s], y[s], s=14, color=BC[b], edgecolor="white", lw=0.3, label=f"Batch {b}")
ax[1].set_xlabel("Growth exponent γ"); ax[1].set_ylabel("log$_{10}$ cycle life"); ax[1].legend(fontsize=7); ax[1].set_title(f"(b) γ (r = {np.corrcoef(F.gam, y)[0, 1]:.2f})", loc="left", fontsize=8)
save(fig, "fig_gamma")
# Methods: fig_main.png
# 1. RMSE in cycles of each model under each protocol; stochastic models: mean over five seeds with the seed standard deviation as error bar.
G = [("Paper", "test1", "Primary test"), ("Paper", "test2", "Secondary test"), ("LOBO", "pooled", "Leave-one-\nbatch-out"), ("Policy-grouped", "pooled", "Policy-\ngrouped CV"), ("Random", "pooled", "Random CV")]
cols = [MC[m_] for m_ in BASE]
fig, ax = plt.subplots(figsize=(7.1, 2.9)); w = 0.105; x = np.arange(len(G))
for i, mo in enumerate(BASE):
    v = [A[(A.protocol == p) & (A.split == s) & (A.model == mo)].RMSE.iloc[0] for p, s, _ in G]; e = [A[(A.protocol == p) & (A.split == s) & (A.model == mo)].RMSE_sd.fillna(0).iloc[0] for p, s, _ in G]
    ax.bar(x + (i - 3.5) * w, np.minimum(v, 440), w, color=cols[i], edgecolor="black" if mo == "PACE" else "white", lw=0.6 if mo == "PACE" else 0.3, yerr=e, error_kw=dict(lw=0.5, capsize=1), label=LAB[mo])
    for xi, vi in zip(x + (i - 3.5) * w, v):
        if vi > 440: ax.text(xi, 444, f"{vi:.0f}", ha="center", va="bottom", fontsize=5.5, rotation=90)
ax.set_xticks(x, [g[2] for g in G]); ax.set_ylabel("RMSE (cycles)"); ax.set_ylim(0, 480)
ax.legend(ncol=8, fontsize=6.4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8); save(fig, "fig_main")
# Methods: fig_parity.png
# 1. Leave-one-batch-out predictions (seed-averaged) against observed cycle life for four models; dashed line: identity, dotted lines: ±20%.
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.1), sharey=True, gridspec_kw=dict(wspace=0.08))
L = P[P.protocol == "LOBO"].groupby(["model", "cell"]).agg(y=("y", "first"), p=("yhat", "mean"), b=("batch", "first")).reset_index()
for ax, mo in zip(axs, ["Variance [3]", "Full [3]", "LightGBM", "PACE"]):
    g = L[L.model == mo]
    for b in (1, 2, 3): s = g.b == b; ax.scatter(10 ** g.y[s], 10 ** g.p[s], s=9, color=BC[b], edgecolor="white", lw=0.25, label=f"Batch {b}")
    t = np.array([120, 2600]); ax.plot(t, t, "k--", lw=0.7); ax.plot(t, 1.2 * t, ":", color="grey", lw=0.6); ax.plot(t, t / 1.2, ":", color="grey", lw=0.6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(120, 2600); ax.set_ylim(120, 2600)
    for aa, tk in ((ax.xaxis, [200, 500, 2000]), (ax.yaxis, [200, 500, 1000, 2000])): aa.set_major_locator(matplotlib.ticker.FixedLocator(tk)); aa.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in tk])); aa.set_minor_formatter(matplotlib.ticker.NullFormatter())
    rm = np.sqrt(np.mean((10 ** g.y - 10 ** g.p) ** 2)); ax.set_title(f"{LAB[mo]} (RMSE {rm:.0f})", fontsize=7.5); ax.set_xlabel("Observed life")
axs[0].set_ylabel("Predicted life"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7); save(fig, "fig_parity")
# Methods: fig_inflation.png
# 1. Pooled RMSE under random 5-fold CV and under leave-one-batch-out for each model (mean over seeds); the gap is the optimism of random splits.
fig, ax = plt.subplots(figsize=(3.45, 2.9))
mods = BASE[::-1]
for j, mo in enumerate(mods):
    r = A[(A.protocol == "Random") & (A.model == mo)].RMSE.iloc[0]; l = A[(A.protocol == "LOBO") & (A.split == "pooled") & (A.model == mo)].RMSE.iloc[0]
    ax.plot([r, l], [j, j], color="#9BD7EF", lw=2.2, zorder=1); ax.scatter(r, j, color=ORANGE, s=22, zorder=2, edgecolor="white", lw=0.4); ax.scatter(l, j, color=NAVY, s=22, zorder=2, edgecolor="white", lw=0.4)
    ax.text(max(r, l) + 8, j, f"+{l - r:.0f}", va="center", fontsize=6.5)
ax.scatter([], [], color=ORANGE, s=22, label="Random CV"); ax.scatter([], [], color=NAVY, s=22, label="Leave-one-batch-out")
ax.set_yticks(range(len(mods)), [LAB[m_] for m_ in mods]); ax.set_xlabel("RMSE (cycles)"); ax.set_xlim(100, 340); ax.legend(fontsize=6.5, loc="lower right"); save(fig, "fig_inflation")
# Methods: fig_ablation.png
# 1. Leave-one-batch-out and secondary-test RMSE of PACE, of PACE without one of its terms, and of PACE with two policy features.
VAR = ["PACE", "PACE w/o γ", "PACE w/o Q2", "PACE w/o IR", "PACE + policy", "Variance [3]"]; VL = ["PACE", "w/o γ", "w/o Q$_2$", "w/o R$_{min}$", "+ policy", "Variance only"]
fig, ax = plt.subplots(figsize=(3.45, 2.6)); x = np.arange(len(VAR)); w = 0.38
for k, (p, s, lab, c) in enumerate([("LOBO", "pooled", "Leave-one-batch-out", NAVY), ("Paper", "test2", "Secondary test", ORANGE)]):
    v = [A[(A.protocol == p) & (A.split == s) & (A.model == mo)].RMSE.iloc[0] for mo in VAR]; ax.bar(x + (k - 0.5) * w, v, w, color=c, label=lab)
    for xi, vi in zip(x + (k - 0.5) * w, v): ax.text(xi, vi + 3, f"{vi:.0f}", ha="center", fontsize=5.6)
ax.set_xticks(x, VL, rotation=25, ha="right"); ax.set_ylabel("RMSE (cycles)"); ax.set_ylim(0, 330); ax.legend(fontsize=6.5, loc="upper left", ncol=2); save(fig, "fig_ablation")
# Methods: fig_budget.png
# 1. Leave-one-batch-out RMSE and MAPE when all features are computed from the first N cycles (ΔQ between cycle N and cycle 10).
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw=dict(wspace=0.28))
for mo, c, mk in (("PACE", NAVY, "o"), ("Variance [3]", CYAN, "s"), ("Full [3]", ORANGE, "^")):
    g = BU[BU.model == mo]; ax[0].plot(g.N, g.RMSE, marker=mk, color=c, label=LAB[mo], lw=1.2, ms=4); ax[1].plot(g.N, g.MAPE, marker=mk, color=c, label=LAB[mo], lw=1.2, ms=4)
for a, t, yl in ((ax[0], "(a) RMSE", "RMSE (cycles)"), (ax[1], "(b) MAPE", "MAPE (%)")): a.set_xlabel("Number of early cycles N"); a.set_ylabel(yl); a.set_title(t, loc="left", fontsize=8); a.set_xticks([40, 60, 80, 100]); a.legend(fontsize=7)
save(fig, "fig_budget")
# Methods: fig_coef.png
# 1. Standardized ridge coefficients of PACE fitted on all 124 cells, with 95% cell-bootstrap intervals (2000 resamples).
fig, ax = plt.subplots(figsize=(3.45, 1.9)); lab = {"varDQ": "v$_{100}$ (ΔQ variance)", "gam": "γ (growth exponent)", "Q2": "Q$_2$ (initial capacity)", "IRmin": "R$_{min}$ (resistance)"}
yy = np.arange(len(CO))[::-1]
ax.errorbar(CO.coef, yy, xerr=[CO.coef - CO.lo, CO.hi - CO.coef], fmt="o", color=NAVY, ecolor=BLUE, capsize=2, ms=4, lw=1)
ax.axvline(0, color="grey", lw=0.6, ls="--"); ax.set_yticks(yy, [lab[f] for f in CO.feature]); ax.set_xlabel("Standardized coefficient (log$_{10}$ cycles per SD)"); save(fig, "fig_coef")
# Methods: fig_bootstrap.png
# 1. RMSE difference (other model minus PACE) with 95% cell-bootstrap intervals (2000 resamples); positive values favour PACE.
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
others = [m_ for m_ in BASE if m_ != "PACE"]
for ax, (p, s, t) in zip(axs, [("Paper", "test2", "Secondary test"), ("LOBO", "pooled", "Leave-one-batch-out"), ("Policy-grouped", "pooled", "Policy-grouped CV")]):
    for j, mo in enumerate(others):
        r = B[(B.protocol == p) & (B.split == s) & (B.comparison == f"PACE vs {mo}")].iloc[0]; c = NAVY if r.p_holm < 0.05 else ORANGE
        ax.errorbar(min(r.delta_RMSE, 300), j, xerr=[[min(r.delta_RMSE, 300) - max(r.lo, -60)], [min(r.hi, 300) - min(r.delta_RMSE, 300)]], fmt="o", color=c, ecolor=c, capsize=2, ms=4, lw=1)
    ax.axvline(0, color="grey", ls="--", lw=0.6); ax.set_title(t, fontsize=8); ax.set_xlim(-60, 310); ax.set_xlabel("ΔRMSE (cycles)")
axs[0].set_yticks(range(len(others)), [LAB[o] for o in others]); axs[0].invert_yaxis()
axs[2].errorbar([], [], fmt="o", color=NAVY, label="Holm p < 0.05"); axs[2].errorbar([], [], fmt="o", color=ORANGE, label="n.s."); axs[2].legend(fontsize=6.5, loc="lower right"); save(fig, "fig_bootstrap")
# Methods: fig_resid.png
# 1. Leave-one-batch-out errors in log10 cycle life (prediction minus observation, seed-averaged) per test batch for four models.
fig, ax = plt.subplots(figsize=(7.1, 2.4)); mods = ["Variance [3]", "Full [3]", "LightGBM", "1-D CNN", "PACE"]; pos = 0; ticks = []
for b in (1, 2, 3):
    for k, mo in enumerate(mods):
        g = L[(L.model == mo) & (L.b == b)]; e = g.p - g.y
        bp = ax.boxplot(e, positions=[pos], widths=0.6, patch_artist=True, showfliers=True, flierprops=dict(ms=2, markeredgecolor="grey"), medianprops=dict(color="white", lw=1))
        bp["boxes"][0].set_facecolor(MC[mo]); bp["boxes"][0].set_edgecolor("black"); bp["boxes"][0].set_linewidth(0.4); pos += 1
    ticks.append(pos - 3); pos += 1
ax.axhline(0, color="grey", lw=0.6, ls="--"); ax.set_xticks(ticks, [f"Test batch {b}" for b in (1, 2, 3)]); ax.set_ylabel("Error in log$_{10}$ life")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=MC[mo], edgecolor="black", lw=0.4, label=LAB[mo]) for k, mo in enumerate(mods)], ncol=5, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0)); save(fig, "fig_resid")
# Methods: fig_conformal.png
# 1. Empirical coverage and median relative width of split-conformal intervals for PACE under leave-one-batch-out, at nominal 90% and 80%.
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw=dict(wspace=0.3)); x = np.arange(3); w = 0.36
for k, (al, c) in enumerate([(0.1, NAVY), (0.2, ORANGE)]):
    g = CF[CF.alpha == al]; ax[0].bar(x + (k - 0.5) * w, g.coverage, w, color=c, label=f"nominal {int(100 * (1 - al))}%"); ax[0].axhline(1 - al, color=c, ls="--", lw=0.8)
    ax[1].bar(x + (k - 0.5) * w, 100 * g.rel_width, w, color=c, label=f"nominal {int(100 * (1 - al))}%")
ax[0].set_xticks(x, ["Batch 1", "Batch 2", "Batch 3"]); ax[0].set_ylabel("Empirical coverage"); ax[0].set_ylim(0, 1.32); ax[0].legend(fontsize=6.5, ncol=2, loc="upper center"); ax[0].set_title("(a) Coverage", loc="left", fontsize=8)
ax[1].set_xticks(x, ["Batch 1", "Batch 2", "Batch 3"]); ax[1].set_ylabel("Median width (% of prediction)"); ax[1].set_ylim(0, 62); ax[1].legend(fontsize=6.5, ncol=2, loc="upper center"); ax[1].set_title("(b) Interval width", loc="left", fontsize=8)
save(fig, "fig_conformal")
print("ok")
# Methods: fig_shift.png
# 1. Distribution of the four PACE inputs per batch (box: quartiles, whiskers: 1.5 IQR) for the 124 cells.
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.1), gridspec_kw=dict(wspace=0.45))
for ax, (f, lab) in zip(axs, [("varDQ", "v$_{100}$"), ("gam", "γ"), ("Q2", "Q$_2$ (Ah)"), ("IRmin", "R$_{min}$ (Ω)")]):
    bp = ax.boxplot([F[f][m.batch == b] for b in (1, 2, 3)], widths=0.6, patch_artist=True, medianprops=dict(color="white", lw=1), flierprops=dict(ms=2, markeredgecolor="grey"))
    for bx, b in zip(bp["boxes"], (1, 2, 3)): bx.set_facecolor(BC[b]); bx.set_edgecolor("black"); bx.set_linewidth(0.4)
    ax.set_xticks([1, 2, 3], ["B1", "B2", "B3"]); ax.set_title(lab, fontsize=8); ax.tick_params(labelsize=6.5)
save(fig, "fig_shift"); print("shift ok")
# Methods: fig_lc.png
# 1. Leave-one-batch-out RMSE and MAPE when a fraction of the training cells of each fold is used (20 random subsamples per fraction).
# 2. Lines: median over subsamples; bands: interquartile range.
LC = pd.read_csv(f"{R}/learning_curve.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.4), gridspec_kw=dict(wspace=0.28))
for mo, col, mk in (("PACE", NAVY, "o"), ("Variance [3]", CYAN, "s"), ("Full [3]", "#0083C1", "^"), ("LightGBM", ORANGE, "D")):
    for a, k in ((ax[0], "RMSE"), (ax[1], "MAPE")):
        g = LC[LC.model == mo].groupby("frac")[k]; md, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
        a.plot(100 * md.index, md.values, marker=mk, color=col, lw=1.2, ms=3.5, label=LAB[mo]); a.fill_between(100 * md.index, q1.values, q3.values, color=col, alpha=0.15, lw=0)
ax[0].set_ylim(100, 470); ax[1].set_ylim(10, 50); ax[0].set_ylabel("RMSE (cycles)"); ax[1].set_ylabel("MAPE (%)")
for a, t in ((ax[0], "(a) RMSE"), (ax[1], "(b) MAPE")): a.set_xlabel("Training cells used (%)"); a.set_title(t, loc="left", fontsize=8); a.set_xticks([30, 50, 75, 100]); a.legend(fontsize=6.5, ncol=4, loc="upper center", columnspacing=0.8, handlelength=1.5)
save(fig, "fig_lc"); print("lc ok")
