# Chronological validation alone does not prevent rolling-feature leakage

**Scope:** Independent synthetic forecasting experiment using pandas 2.2.3 and NumPy 2.3.5 (Python 3.12.16). Not a pandas defect report or upstream pull request.

## Design

For one-step forecasting of y[t], compare a lagged value alone, lagged value plus a historical rolling mean computed after shifting one row, and lagged value plus the unshifted rolling mean including the target. The two rolling models use identical predictor counts, least-squares estimators, training and evaluation rows.

Generate synthetic AR(1) observations y[t] = phi*y[t-1] + epsilon[t], with standard normal independent innovations. Three coefficients (0, 0.3, 0.85), three windows (3, 7, 20), and 32 random seeds. Each series contains 1,500 observations after a 250-observation burn-in. Train rows 20–999, test rows 1000–1499. Previously observed test-set values are available for subsequent one-step forecasts. This is not recursive multistep forecasting.

## Results

| AR coefficient | Window | Honest MAE | Honest RMSE | Leaked MAE | Leaked RMSE | Apparent RMSE reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 3 | 0.809302 | 1.012721 | 0.567295 | 0.712386 | 29.65% |
| 0.00 | 7 | 0.809316 | 1.012966 | 0.734124 | 0.921180 | 9.04% |
| 0.00 | 20 | 0.808724 | 1.012325 | 0.785558 | 0.983764 | 2.82% |
| 0.30 | 3 | 0.809420 | 1.012801 | 0.566009 | 0.711668 | 29.72% |
| 0.30 | 7 | 0.809221 | 1.012873 | 0.762537 | 0.956166 | 5.58% |
| 0.30 | 20 | 0.808557 | 1.012225 | 0.796093 | 0.996793 | 1.52% |
| 0.85 | 3 | 0.809314 | 1.012879 | 0.570150 | 0.714683 | 29.44% |
| 0.85 | 7 | 0.808701 | 1.012345 | 0.798543 | 0.999503 | 1.27% |
| 0.85 | 20 | 0.808530 | 1.012383 | 0.807790 | 1.010895 | 0.15% |

Mean held-out MAE/RMSE across seeds, with 16,000 scored observations per configuration. Reduction is calculated separately for each seed and averaged. In the white-noise control, no historical signal exists in the population, yet the invalid three-observation feature improves reported RMSE by 29.65% (across-seed SD 1.68 percentage points). Honest models remain close to the known AR oracle mean RMSE of 1.011176.

288 seed/configuration combinations; 144,000 evaluation positions across configurations (not all independent because streams are reused); 2,304 structural checks passed. Two runs were byte-identical.

The structural checks independently reconstruct windows, verify chronology, and modify all targets from the first test prediction onward. Historical features remain unchanged up to that prediction time, while the invalid feature changes by the added value divided by window size.

## Practical implications and limitations

Chronological splitting alone does not establish feature availability. Features must be calculated from values observable at prediction time. A shift before rolling is appropriate here for a regularly indexed one-step series. Publication delays, irregular timestamps, multiple entities, revised observations and longer horizons require additional availability checks. This study is a demonstration of feature misalignment, not a library defect. Stationary Gaussian AR(1), linear models, predetermined windows and a fixed split limit generalization.

Primary references: [pandas 2.2 Series.rolling](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.Series.rolling.html), [Series.shift](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.Series.shift.html).

## Reproduce

Save as audit.py. Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit.py.

```python
import platform
import numpy as np
import pandas as pd

N = 1500
SPLIT = 1000
BURN = 250
SEEDS = range(20261230, 20261262)
PHIS = (0., .3, .85)
WINDOWS = (3, 7, 20)


def series(seed, phi):
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=N + BURN)
    y = np.zeros_like(eps)
    for t in range(1, len(y)):
        y[t] = phi*y[t-1] + eps[t]
    return y[BURN:]


def matrices(y, w):
    s = pd.Series(y)
    lag1 = s.shift(1).to_numpy()
    honest = s.shift(1).rolling(w).mean().to_numpy()
    leaked = s.rolling(w).mean().to_numpy()
    return lag1, honest, leaked


def fit_predict(x, y, idx):
    train = idx < SPLIT
    design = np.column_stack([np.ones(len(idx)), x])
    b = np.linalg.lstsq(design[train], y[idx[train]], rcond=None)[0]
    return design[~train] @ b


def metrics(pred, actual):
    err = pred - actual
    return np.mean(np.abs(err)), np.sqrt(np.mean(err**2))


def run():
    print("python", platform.python_version(), "numpy", np.__version__, "pandas", pd.__version__)
    print("seeds", len(SEEDS), "N", N, "split", SPLIT, "burn", BURN)
    print("phi,w,lag1_mae,lag1_rmse,lagged_mae,lagged_rmse,leaked_mae,leaked_rmse,oracle_mae,oracle_rmse,rmse_reduction_pct,paired_sd_pp")
    nchecks = 0
    for phi in PHIS:
        for w in WINDOWS:
            rows = []
            for seed in SEEDS:
                y = series(seed, phi)
                lag1, honest, leaked = matrices(y, w)
                # Common rows across all window lengths and all alternatives.
                idx = np.arange(max(WINDOWS), N)
                windows = np.lib.stride_tricks.sliding_window_view(y, w)
                np.testing.assert_allclose(lag1[idx], y[idx-1], atol=0, rtol=0)
                np.testing.assert_allclose(honest[idx], windows[idx-w].mean(axis=1), atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(leaked[idx], windows[idx-w+1].mean(axis=1), atol=1e-12, rtol=1e-12)
                # At evaluation cutoff, an observation from that time or later
                # must not influence the one-step feature for that time.
                changed = y.copy()
                changed[SPLIT:] += 1000
                a, h, l = matrices(changed, w)
                np.testing.assert_array_equal(lag1[:SPLIT+1], a[:SPLIT+1])
                np.testing.assert_array_equal(honest[:SPLIT+1], h[:SPLIT+1])
                np.testing.assert_allclose(l[SPLIT]-leaked[SPLIT], 1000/w, atol=1e-12)
                # Verify chronological split and matched test outcomes.
                train = idx < SPLIT
                assert idx[train][-1] < idx[~train][0]
                assert idx[~train].size == N-SPLIT
                nchecks += 8
                actual = y[idx[~train]]
                pred0 = fit_predict(lag1[idx, None], y, idx)
                predh = fit_predict(np.column_stack([lag1[idx], honest[idx]]), y, idx)
                predl = fit_predict(np.column_stack([lag1[idx], leaked[idx]]), y, idx)
                oracle = phi*y[idx[~train]-1]
                row = (*metrics(pred0, actual), *metrics(predh, actual),
                       *metrics(predl, actual), *metrics(oracle, actual))
                rows.append(row)
            r = np.asarray(rows)
            reductions = 100*(r[:,3]-r[:,5])/r[:,3]
            summary = [phi, w, *r.mean(axis=0), reductions.mean(), reductions.std(ddof=1)]
            print(",".join((str(phi),str(w),*(f"{x:.6f}" for x in summary[2:]))))
    print("structural checks passed", nchecks)
    print("matched held-out target positions per configuration", len(SEEDS)*(N-SPLIT))


if __name__ == "__main__":
    run()
```

Executed output:

```text
python 3.12.16 numpy 2.3.5 pandas 2.2.3
seeds 32 N 1500 split 1000 burn 250
phi,w,lag1_mae,lag1_rmse,lagged_mae,lagged_rmse,leaked_mae,leaked_rmse,oracle_mae,oracle_rmse,rmse_reduction_pct,paired_sd_pp
0.0,3,0.808714,1.012072,0.809302,1.012721,0.567295,0.712386,0.807993,1.011176,29.648287,1.677438
0.0,7,0.808714,1.012072,0.809316,1.012966,0.734124,0.921180,0.807993,1.011176,9.040392,1.674969
0.0,20,0.808714,1.012072,0.808724,1.012325,0.785558,0.983764,0.807993,1.011176,2.817310,0.707214
0.3,3,0.808644,1.012053,0.809420,1.012801,0.566009,0.711668,0.807993,1.011176,29.722832,1.602788
0.3,7,0.808644,1.012053,0.809221,1.012873,0.762537,0.956166,0.807993,1.011176,5.576623,1.605642
0.3,20,0.808644,1.012053,0.808557,1.012225,0.796093,0.996793,0.807993,1.011176,1.518089,0.646947
0.85,3,0.808896,1.012495,0.809314,1.012879,0.570150,0.714683,0.807993,1.011176,29.436780,1.662730
0.85,7,0.808896,1.012495,0.808701,1.012345,0.798543,0.999503,0.807993,1.011176,1.266615,0.817263
0.85,20,0.808896,1.012495,0.808530,1.012383,0.807790,1.010895,0.807993,1.011176,0.145732,0.249362
structural checks passed 2304
matched held-out target positions per configuration 16000
```
