"""Paper 7 experiments: early-life prediction on Severson et al. (2019) under four evaluation protocols.
Usage: python p7_run.py DATA_DIR OUT_DIR"""
import sys, re, json, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import skew, kurtosis
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, DotProduct, ConstantKernel as C
from sklearn.model_selection import GroupKFold, KFold
import lightgbm as lgb, torch, torch.nn as nn
D, OUT = sys.argv[1:3]; torch.set_num_threads(2)
d = np.load(f"{D}/battery_compact.npz"); m = pd.read_csv(f"{D}/battery_meta.csv")
S, K, Q = d["summary"], list(d["summary_keys"]), d["Qdlin"]; ix = {k: i for i, k in enumerate(K)}
y = np.log10(m.cycle_life.values); n = len(y)
# ---------------- features (each computed from the cell's own first 100 cycles)
QD = S[:, ix["QD"]]; IR = S[:, ix["IR"]].copy(); IR[IR <= 0] = np.nan; CT = S[:, ix["chargetime"]]; TA = S[:, ix["Tavg"]]
dq = Q[:, 99] - Q[:, 9]
lv = lambda k: np.log10(np.nanvar(Q[:, k] - Q[:, 9], 1))
ks = np.arange(19, 100); LV = np.stack([lv(k) for k in ks], 1); lk = np.log10(ks - 9.0)
gam = np.array([np.polyfit(lk[np.isfinite(r)], r[np.isfinite(r)], 1)[0] for r in LV])
F = pd.DataFrame(dict(varDQ=np.log10(np.nanvar(dq, 1)), minDQ=np.log10(np.abs(np.nanmin(dq, 1))),
                      skewDQ=np.log10(np.abs(skew(dq, 1, nan_policy="omit"))), kurtDQ=np.log10(np.abs(kurtosis(dq, 1, nan_policy="omit"))),
                      Q2=QD[:, 1], dQmax=np.nanmax(QD[:, 1:100], 1) - QD[:, 1], IRmin=np.nanmin(IR[:, 1:100], 1), dIR=IR[:, 99] - IR[:, 1],
                      ct5=np.nanmean(CT[:, 1:6], 1), Tint=np.nansum(TA[:, 1:100], 1), gam=gam))
x = np.arange(1, 100); fit = [np.polyfit(x[np.isfinite(r)], r[np.isfinite(r)], 1) for r in QD[:, 1:100]]
F["slope"] = [f[0] for f in fit]; F["icpt"] = [f[1] for f in fit]
def pol(s):
    a = re.match(r"([\d.]+)C\((\d+)%\)-([\d.]+)C?", s); c1, q1, c2 = float(a[1]), float(a[2]), float(a[3])
    th = q1 / 100 / c1 + (80 - q1) / 100 / c2
    return dict(C1=c1, Q1=q1, C2=c2, Cavg=0.8 / th, Cw2=(q1 * c1 ** 2 + (80 - q1) * c2 ** 2) / 80)
F = F.join(pd.DataFrame([pol(s) for s in m.policy]))
F.to_csv(f"{OUT}/features.csv", index=False)
SEV = {"Variance": ["varDQ"], "Discharge": ["minDQ", "varDQ", "skewDQ", "kurtDQ", "Q2", "dQmax"],
       "Full": ["minDQ", "varDQ", "slope", "icpt", "Q2", "ct5", "Tint", "IRmin", "dIR"]}
PACE = ["varDQ", "gam", "Q2", "IRmin"]
ALLF = SEV["Full"] + ["skewDQ", "kurtDQ", "dQmax", "gam", "C1", "Q1", "C2", "Cavg", "Cw2"]
# curve input for the CNN: smoothed ΔQ(V), 250 points
from scipy.ndimage import uniform_filter1d
CUR = uniform_filter1d(np.nan_to_num(dq), 9, axis=1)[:, ::4].astype(np.float32)
# ---------------- models
def en(cols):
    return lambda a, b, s: make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[.1, .5, .9, .99, 1], cv=4, max_iter=100000)).fit(F[cols].values[a], y[a]).predict(F[cols].values[b])
def lin(cols):
    return lambda a, b, s: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 1, 30))).fit(F[cols].values[a], y[a]).predict(F[cols].values[b])
def lgbm(a, b, s):
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=7, min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=s, verbose=-1).fit(F[ALLF].values[a], y[a]).predict(F[ALLF].values[b])
def rf(a, b, s):
    return RandomForestRegressor(500, min_samples_leaf=2, max_features=0.5, random_state=s, n_jobs=2).fit(F[ALLF].values[a], y[a]).predict(F[ALLF].values[b])
def gpr(a, b, s):
    X = F[SEV["Full"]].values; mu, sd = X[a].mean(0), X[a].std(0); Z = (X - mu) / sd
    k = C(1.0) * DotProduct(1.0) + C(0.1) * RBF(np.ones(Z.shape[1])) + WhiteKernel(0.01)
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=s).fit(Z[a], y[a]).predict(Z[b])
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(1, 8, 9, padding=4), nn.GELU(), nn.MaxPool1d(2), nn.Conv1d(8, 16, 9, padding=4), nn.GELU(), nn.MaxPool1d(2),
                            nn.Conv1d(16, 16, 9, padding=4), nn.GELU(), nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, 1))
    def forward(s, x): return s.f(x).squeeze(-1)
def cnn(a, b, s):
    torch.manual_seed(s); np.random.seed(s)
    X = CUR / np.abs(CUR[a]).max(); ym, ys = y[a].mean(), y[a].std()
    xa = torch.tensor(X[a])[:, None]; ya = torch.tensor((y[a] - ym) / ys, dtype=torch.float32); net = Net(); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
    for ep in range(400):
        net.train(); p = torch.randperm(len(xa))
        for i in range(0, len(p), 16):
            j = p[i:i + 16]; opt.zero_grad(); l = ((net(xa[j]) - ya[j]) ** 2).mean(); l.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(torch.tensor(X[b])[:, None]).numpy() * ys + ym
MODELS = {"Variance [3]": (en(SEV["Variance"]), False), "Discharge [3]": (en(SEV["Discharge"]), False), "Full [3]": (en(SEV["Full"]), False),
          "GPR": (gpr, False), "Random forest": (rf, True), "LightGBM": (lgbm, True), "1-D CNN": (cnn, True), "PACE": (lin(PACE), False),
          "PACE w/o γ": (lin(["varDQ", "Q2", "IRmin"]), False), "PACE w/o Q2": (lin(["varDQ", "gam", "IRmin"]), False),
          "PACE w/o IR": (lin(["varDQ", "gam", "Q2"]), False), "PACE + policy": (lin(PACE + ["Cw2", "Cavg"]), False)}
# ---------------- protocols
sp = m.paper_split.values; pol_id = pd.factorize(m.policy)[0]
PROT = {"Paper": [("test1", sp == "train", sp == "test1"), ("test2", sp == "train", sp == "test2")],
        "LOBO": [(f"batch{b}", m.batch.values != b, m.batch.values == b) for b in (1, 2, 3)]}
gk = []
for r in range(3):
    perm = np.random.default_rng(100 + r).permutation(pol_id.max() + 1); g = perm[pol_id]
    for k, (a, b) in enumerate(GroupKFold(5).split(np.zeros(n), groups=g)):
        A = np.zeros(n, bool); B = np.zeros(n, bool); A[a] = True; B[b] = True; gk.append((f"r{r}f{k}", A, B))
PROT["Policy-grouped"] = gk
rk = []
for r in range(5):
    for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=200 + r).split(np.zeros(n))):
        A = np.zeros(n, bool); B = np.zeros(n, bool); A[a] = True; B[b] = True; rk.append((f"r{r}f{k}", A, B))
PROT["Random"] = rk
rows = []; t0 = time.time()
for pn, folds in PROT.items():
    for mn, (f, stoch) in MODELS.items():
        for s in (range(5) if stoch else [0]):
            for fn, a, b in folds:
                p = f(np.where(a)[0], np.where(b)[0], s)
                rows += [dict(protocol=pn, fold=fn, model=mn, seed=s, cell=m.cell[i], batch=m.batch[i], y=y[i], yhat=float(pi)) for i, pi in zip(np.where(b)[0], p)]
        print(pn, mn, round(time.time() - t0), flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/predictions.csv", index=False)
json.dump(dict(n_cells=int(n), n_policies=int(pol_id.max() + 1), PACE=PACE, ALLF=ALLF), open(f"{OUT}/info.json", "w"), indent=1)
