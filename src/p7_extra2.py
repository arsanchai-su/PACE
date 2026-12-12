"""Batch shift of features, sensitivity of PACE to its settings, error by life range. Usage: python p7_extra2.py DATA RES"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D, R = sys.argv[1:3]
d = np.load(f"{D}/battery_compact.npz"); m = pd.read_csv(f"{D}/battery_meta.csv"); S, K, Q = d["summary"], list(d["summary_keys"]), d["Qdlin"]
ix = {k: i for i, k in enumerate(K)}; y = np.log10(m.cycle_life.values); c = 10 ** y; F = pd.read_csv(f"{R}/features.csv")
QD = S[:, ix["QD"]]; IR = S[:, ix["IR"]].copy(); IR[IR <= 0] = np.nan
# 1. feature distribution per batch
T = F.assign(batch=m.batch)[["batch", "varDQ", "gam", "Q2", "IRmin"]].groupby("batch").agg(["mean", "std"]); T.columns = ["_".join(x) for x in T.columns]
T.to_csv(f"{R}/feature_by_batch.csv"); print(T.round(4))
# 2. sensitivity
LOBO = [(m.batch.values != b, m.batch.values == b) for b in (1, 2, 3)]
def lobo(X):
    p = np.zeros(len(y))
    for a, b in LOBO: p[b] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 1, 30))).fit(X[a], y[a]).predict(X[b])
    e = 10 ** p; return np.sqrt(np.mean((e - c) ** 2)), 100 * np.mean(np.abs(e - c) / c)
def gam(k0, base=9, kend=99):
    ks = np.arange(k0, kend + 1); lk = np.log10(ks - base)
    LV = np.stack([np.log10(np.nanvar(Q[:, k] - Q[:, base], 1)) for k in ks], 1)
    return np.array([np.polyfit(lk[np.isfinite(r_)], r_[np.isfinite(r_)], 1)[0] for r_ in LV])
rows = []
base = F[["varDQ", "Q2", "IRmin"]].values
for k0, lab in ((14, "15–100"), (19, "20–100 (default)"), (29, "30–100"), (49, "50–100")):
    rm, mp = lobo(np.c_[base, gam(k0)]); rows.append(dict(setting="γ window, cycles " + lab, RMSE=rm, MAPE=mp))
v20 = np.log10(np.nanvar(Q[:, 99] - Q[:, 19], 1)); g20 = gam(29, base=19)
rm, mp = lobo(np.c_[v20, g20, F.Q2, F.IRmin]); rows.append(dict(setting="Reference cycle 20 instead of 10", RMSE=rm, MAPE=mp))
q2m = np.nanmedian(QD[:, 1:6], 1); rm, mp = lobo(np.c_[F.varDQ, F.gam, q2m, F.IRmin]); rows.append(dict(setting="Q₂ replaced by median capacity of cycles 2–6", RMSE=rm, MAPE=mp))
irm = np.nanmedian(IR[:, 1:100], 1); rm, mp = lobo(np.c_[F.varDQ, F.gam, F.Q2, irm]); rows.append(dict(setting="R_min replaced by median resistance", RMSE=rm, MAPE=mp))
from sklearn.linear_model import LinearRegression
p = np.zeros(len(y)); X = F[["varDQ", "gam", "Q2", "IRmin"]].values
for a, b in LOBO: p[b] = LinearRegression().fit(X[a], y[a]).predict(X[b])
e = 10 ** p; rows.append(dict(setting="Ordinary least squares (no penalty)", RMSE=np.sqrt(np.mean((e - c) ** 2)), MAPE=100 * np.mean(np.abs(e - c) / c)))
Sx = pd.DataFrame(rows); Sx.to_csv(f"{R}/sensitivity.csv", index=False); print(Sx.round(1))
# 3. error by life range under LOBO (seed-averaged)
P = pd.read_csv(f"{R}/predictions.csv"); L = P[P.protocol == "LOBO"].groupby(["model", "cell"]).agg(y=("y", "first"), p=("yhat", "mean")).reset_index()
L["life"] = 10 ** L.y; L["bin"] = pd.cut(L.life, [0, 600, 1000, 3000], labels=["< 600", "600–1000", "> 1000"])
E = L.assign(se=(10 ** L.y - 10 ** L.p) ** 2, ape=100 * np.abs(10 ** L.y - 10 ** L.p) / 10 ** L.y, bias=100 * (10 ** L.p - 10 ** L.y) / 10 ** L.y).groupby(["model", "bin"]).agg(n=("se", "size"), RMSE=("se", lambda s: np.sqrt(s.mean())), MAPE=("ape", "mean"), bias=("bias", "mean")).reset_index()
E.to_csv(f"{R}/error_by_life.csv", index=False); print(E[E.model.isin(["Variance [3]", "Full [3]", "LightGBM", "1-D CNN", "PACE"])].round(1).to_string())
