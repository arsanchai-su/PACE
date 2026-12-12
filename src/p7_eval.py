"""Metrics and paired bootstrap for Paper 7. Usage: python p7_eval.py RES_DIR"""
import sys, numpy as np, pandas as pd
R = sys.argv[1]; P = pd.read_csv(f"{R}/predictions.csv")
P["c"] = 10 ** P.y; P["ch"] = 10 ** P.yhat; P["se"] = (P.c - P.ch) ** 2; P["ape"] = 100 * np.abs(P.c - P.ch) / P.c
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj
rows = []
for (pr, mo, sd), g in P.groupby(["protocol", "model", "seed"]):
    if pr == "Paper":
        for f, h in g.groupby("fold"): rows.append(dict(protocol=pr, split=f, model=mo, seed=sd, RMSE=np.sqrt(h.se.mean()), MAPE=h.ape.mean()))
    elif pr == "LOBO":
        rows.append(dict(protocol=pr, split="pooled", model=mo, seed=sd, RMSE=np.sqrt(g.se.mean()), MAPE=g.ape.mean()))
        for f, h in g.groupby("fold"): rows.append(dict(protocol=pr, split=f, model=mo, seed=sd, RMSE=np.sqrt(h.se.mean()), MAPE=h.ape.mean()))
    else:
        g = g.assign(rep=g.fold.str[:2]); r = g.groupby("rep").apply(lambda h: pd.Series(dict(RMSE=np.sqrt(h.se.mean()), MAPE=h.ape.mean())))
        rows.append(dict(protocol=pr, split="pooled", model=mo, seed=sd, RMSE=r.RMSE.mean(), MAPE=r.MAPE.mean()))
M = pd.DataFrame(rows); M.to_csv(f"{R}/metrics_by_seed.csv", index=False)
A = M.groupby(["protocol", "split", "model"]).agg(RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std"), MAPE=("MAPE", "mean"), MAPE_sd=("MAPE", "std")).reset_index()
A.to_csv(f"{R}/metrics.csv", index=False)
# paired bootstrap of PACE against each other model on seed- and repeat-averaged predictions
E = P.groupby(["protocol", "fold", "model", "cell"]).agg(y=("c", "first"), p=("ch", "mean"), batch=("batch", "first")).reset_index()
E = E.assign(rep=np.where(E.protocol.isin(["Policy-grouped", "Random"]), E.fold.str[:2], E.fold))
B = []; rng = np.random.default_rng(0)
for (pr, sl), g in [(("Paper", "test1"), E[(E.protocol == "Paper") & (E.fold == "test1")]), (("Paper", "test2"), E[(E.protocol == "Paper") & (E.fold == "test2")]),
                     (("LOBO", "pooled"), E[E.protocol == "LOBO"]), (("Policy-grouped", "pooled"), E[E.protocol == "Policy-grouped"]), (("Random", "pooled"), E[E.protocol == "Random"])]:
    W = g.pivot_table(index=["rep", "cell"], columns="model", values="p").reset_index(); yv = g.groupby(["rep", "cell"]).y.first().reindex(pd.MultiIndex.from_frame(W[["rep", "cell"]])).values
    cells = W.cell.unique(); ci = {c: np.where(W.cell.values == c)[0] for c in cells}
    draws = [np.concatenate([ci[c] for c in rng.choice(cells, len(cells))]) for _ in range(2000)]
    def rmse(col, idx): return np.sqrt(np.mean((W[col].values[idx] - yv[idx]) ** 2))
    for mo in [c for c in W.columns if c not in ("rep", "cell", "PACE")]:
        dlt = rmse(mo, np.arange(len(W))) - rmse("PACE", np.arange(len(W)))
        bs = np.array([rmse(mo, i) - rmse("PACE", i) for i in draws])
        B.append(dict(protocol=pr, split=sl, comparison=f"PACE vs {mo}", delta_RMSE=dlt, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
B = pd.DataFrame(B)
B["p_holm"] = np.nan
for k, g in B[~B.comparison.str.contains("PACE w|PACE \\+")].groupby(["protocol", "split"]): B.loc[g.index, "p_holm"] = holm(g.p.values)
B.to_csv(f"{R}/bootstrap.csv", index=False)
pd.set_option("display.width", 200)
print(A.pivot_table(index="model", columns=["protocol", "split"], values="RMSE").round(1).to_string())
print(A.pivot_table(index="model", columns=["protocol", "split"], values="MAPE").round(1).to_string())
print(B.round(3).to_string())
