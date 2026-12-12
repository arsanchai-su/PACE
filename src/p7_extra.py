"""Extra analyses: cycle budget, coefficients, conformal intervals. Usage: python p7_extra.py DATA RES"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
D, R = sys.argv[1:3]
d = np.load(f"{D}/battery_compact.npz"); m = pd.read_csv(f"{D}/battery_meta.csv"); S, K, Q = d["summary"], list(d["summary_keys"]), d["Qdlin"]
ix = {k: i for i, k in enumerate(K)}; y = np.log10(m.cycle_life.values); c = 10 ** y
QD = S[:, ix["QD"]]; IR = S[:, ix["IR"]].copy(); IR[IR <= 0] = np.nan
F0 = pd.read_csv(f"{R}/features.csv")
def feats(N):
    b = N - 1; dq = Q[:, b] - Q[:, 9]; ks = np.arange(19, N); lk = np.log10(ks - 9.0)
    LV = np.stack([np.log10(np.nanvar(Q[:, k] - Q[:, 9], 1)) for k in ks], 1)
    gam = np.array([np.polyfit(lk[np.isfinite(r)], r[np.isfinite(r)], 1)[0] for r in LV])
    x = np.arange(1, N); fit = [np.polyfit(x[np.isfinite(r)], r[np.isfinite(r)], 1) for r in QD[:, 1:N]]
    return pd.DataFrame(dict(varDQ=np.log10(np.nanvar(dq, 1)), minDQ=np.log10(np.abs(np.nanmin(dq, 1))), gam=gam, Q2=QD[:, 1], IRmin=np.nanmin(IR[:, 1:N], 1),
                             dIR=IR[:, b] - IR[:, 1], slope=[f[0] for f in fit], icpt=[f[1] for f in fit], ct5=F0.ct5, Tint=np.nansum(S[:, ix["Tavg"], 1:N], 1)))
lin = lambda X, a, b: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 1, 30))).fit(X[a], y[a]).predict(X[b])
enf = lambda X, a, b: make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[.1, .5, .9, .99, 1], cv=4, max_iter=100000)).fit(X[a], y[a]).predict(X[b])
LOBO = [(m.batch.values != bb, m.batch.values == bb) for bb in (1, 2, 3)]
rows = []
for N in (40, 60, 80, 100):
    Fn = feats(N)
    for nm, cols, f in (("PACE", ["varDQ", "gam", "Q2", "IRmin"], lin), ("Variance [3]", ["varDQ"], enf), ("Full [3]", ["minDQ", "varDQ", "slope", "icpt", "Q2", "ct5", "Tint", "IRmin", "dIR"], enf)):
        p = np.zeros(len(y))
        for a, b in LOBO: p[b] = f(Fn[cols].values, a, b)
        e = 10 ** p; rows.append(dict(N=N, model=nm, RMSE=np.sqrt(np.mean((e - c) ** 2)), MAPE=100 * np.mean(np.abs(e - c) / c)))
B = pd.DataFrame(rows); B.to_csv(f"{R}/budget.csv", index=False); print(B.round(1).to_string())
# standardized coefficients of PACE on all cells, with cell bootstrap
cols = ["varDQ", "gam", "Q2", "IRmin"]; X = F0[cols].values; Z = (X - X.mean(0)) / X.std(0)
mod = RidgeCV(alphas=np.logspace(-4, 1, 30)).fit(Z, y); rng = np.random.default_rng(0); bs = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y)); bs.append(RidgeCV(alphas=np.logspace(-4, 1, 30)).fit(Z[i], y[i]).coef_)
bs = np.array(bs); Cf = pd.DataFrame(dict(feature=cols, coef=mod.coef_, lo=np.percentile(bs, 2.5, 0), hi=np.percentile(bs, 97.5, 0))); Cf.to_csv(f"{R}/coefficients.csv", index=False); print(Cf.round(4))
# split-conformal intervals under LOBO: inner 5-fold residuals on the training batches
rows = []
for alpha in (0.1, 0.2):
    for (a, b), bb in zip(LOBO, (1, 2, 3)):
        ia = np.where(a)[0]; res = np.zeros(len(ia))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(ia): res[te] = np.abs(y[ia[te]] - lin(X, ia[tr], ia[te]))
        qh = np.quantile(res, min(1, np.ceil((len(res) + 1) * (1 - alpha)) / len(res))); p = lin(X, a, b)
        lo, hi = 10 ** (p - qh), 10 ** (p + qh); cov = np.mean((c[b] >= lo) & (c[b] <= hi))
        rows.append(dict(alpha=alpha, batch=bb, coverage=cov, median_width=np.median(hi - lo), rel_width=np.median((hi - lo) / 10 ** p)))
Cc = pd.DataFrame(rows); Cc.to_csv(f"{R}/conformal.csv", index=False); print(Cc.round(3).to_string())
