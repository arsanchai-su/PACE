"""Learning curve under leave-one-batch-out: subsample the training cells. Usage: python p7_lc.py DATA RES"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
src = open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "p7_run.py")).read().split("rows = []; t0")[0]; exec(src)
R = sys.argv[2]; c = 10 ** y; rows = []
for frac in (0.3, 0.5, 0.75, 1.0):
    for rep in range(20 if frac < 1 else 1):
        rng = np.random.default_rng(1000 + rep)
        for mn in ["Variance [3]", "Full [3]", "LightGBM", "PACE"]:
            f = MODELS[mn][0]; p = np.zeros(len(y))
            for bb in (1, 2, 3):
                a = np.where(m.batch.values != bb)[0]; b = np.where(m.batch.values == bb)[0]
                a = np.sort(rng.choice(a, max(8, int(round(frac * len(a)))), replace=False)); p[b] = f(a, b, rep)
            e = 10 ** p; rows.append(dict(frac=frac, rep=rep, model=mn, RMSE=np.sqrt(np.mean((e - c) ** 2)), MAPE=100 * np.mean(np.abs(e - c) / c)))
L = pd.DataFrame(rows); L.to_csv(f"{R}/learning_curve.csv", index=False)
print(L.groupby(["model", "frac"]).agg(RMSE=("RMSE", "mean"), sd=("RMSE", "std"), MAPE=("MAPE", "mean")).round(1))
