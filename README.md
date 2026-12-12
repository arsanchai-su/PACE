# PACE: physics-anchored early prediction of battery cycle life

Code and results for the IEEE Access manuscript *Parsimonious Physics-Anchored Early Prediction of Lithium-Ion Battery Cycle Life Across Test Batches and Charging Policies* (A. Sukkuea, N. K. Tharu, P. Akkajit).

## Data
The 124 LFP/graphite cells of Severson et al., *Nature Energy* 4, 383–391 (2019), doi:10.1038/s41560-019-0356-8, available from the data portal of the Toyota Research Institute (https://data.matr.io/1/). The data are **not** redistributed here.

## How to reproduce
1. `notebooks/P7_Step1_Extract_Battery_Data.ipynb` (Colab, CPU): downloads the three batch files, applies the cleaning steps of the authors' loading code and writes `battery_compact.zip` (124 cells).
2. `notebooks/P7_Step2_Run_All.ipynb` (Colab or any machine, CPU): runs all experiments and draws all figures.

Or locally: `python src/p7_run.py DATA RES`, then `p7_eval.py RES`, `p7_extra.py DATA RES`, `p7_extra2.py DATA RES`, `p7_lc.py DATA RES`, `p7_time.py DATA RES`, `p7_figs.py DATA RES FIGS`, `p7_arch.py FIGS`.

## Files
| Path | Content |
|---|---|
| `src/p7_run.py` | Features, 12 models (7 baselines, PACE, 4 ablations), 4 protocols; writes `predictions.csv`, `features.csv` |
| `src/p7_eval.py` | RMSE/MAPE per protocol and seed; paired cell bootstrap with Holm correction |
| `src/p7_extra.py` | Number of early cycles, coefficients with bootstrap intervals, conformal intervals |
| `src/p7_extra2.py` | Feature shift per batch, sensitivity analysis, error by life range |
| `src/p7_lc.py` | Learning curve (training-set size) |
| `src/p7_time.py` | Fit and prediction time |
| `src/p7_figs.py`, `src/p7_arch.py` | All figures (700 dpi) |
| `results/` | All predictions and result tables used in the manuscript |
| `figures/` | Figures of the manuscript |

Requirements: Python ≥ 3.10, numpy, scipy, pandas, scikit-learn, lightgbm, torch, matplotlib.

## License
MIT (code). The battery data remain subject to the terms of their original publishers.
