"""Fit and prediction time per model on one leave-one-batch-out fold. Usage: python p7_time.py DATA RES"""
import sys, time, numpy as np, pandas as pd
src = open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "p7_run.py")).read().split("rows = []; t0")[0]
exec(src)
a = np.where(m.batch.values != 3)[0]; b = np.where(m.batch.values == 3)[0]; out = []
for mn, (f, st) in MODELS.items():
    ts = []
    for r in range(3 if mn != "1-D CNN" else 1):
        t = time.time(); f(a, b, 0); ts.append(time.time() - t)
    out.append(dict(model=mn, seconds=float(np.median(ts))))
pd.DataFrame(out).to_csv(f"{OUT}/runtime.csv", index=False); print(pd.DataFrame(out).round(3))
