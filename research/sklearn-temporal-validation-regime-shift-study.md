# Temporal validation and training-window selection under forecasting regime shift

Independent reproducible numerical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0.

## Design

Five synthetic scenarios repeated with 60 seeds. Six independent normal predictors and unit Gaussian outcome noise. First 600 observations development, final 120 holdout. Ridge alpha=1. Candidate windows 32,64,128,256 or all history. Compare shuffled five-fold CV (retrospective comparator, not chronological), expanding five 100-point blocks, recent-origin five 40-point blocks. Chronological gap one observation. Predictors known at issuance. Select before holdout; train on corresponding recent development points without refitting on holdout. Conditional analytic MSE = 1 + squared coefficient error + squared intercept.

Executed 300 datasets, 24,000 actual Ridge fits, 900 selection outcomes, 32,100 successful assertions.

|Scenario|Shuffled CV MSE|Expanding CV MSE|Recent CV MSE|
|---|---:|---:|---:|
|Stationary|1.020981|1.026476|1.027023|
|Gradual drift|7.645094|1.229498|1.284958|
|Early abrupt shift|6.258646|1.293971|1.293971|
|Late abrupt shift|11.330538|7.897693|1.295300|
|Unexpected holdout reversion|2.612557|13.233201|13.233201|

Late shift window selection:
|Method|32|64|128|256|All|
|---|---:|---:|---:|---:|---:|
|Shuffled|0|0|0|0|60|
|Expanding|5|6|10|13|26|
|Recent|58|2|0|0|0|

Recent-origin validation reduced mean late-shift heldout MSE by 88.57%, winning all 60 paired trials; paired difference −10.035237 (Monte Carlo SE 0.180671). Analytic conditional risks 10.980851, 7.589440, 1.278604. Stationary controls approximately equal, while unexpected reversion favored the all-history approach. Recent adaptation is not universally preferable.

## Reproduction

```python
import numpy as np
import sklearn
import sys
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.linear_model import Ridge
from collections import Counter
from math import sqrt

print(sys.version.split()[0], np.__version__, sklearn.__version__)
N, H, P = 600, 120, 6
windows = (32, 64, 128, 256, None)
methods = ("random", "expanding", "recent")
scenarios = ("stationary", "gradual", "early_shift", "late_shift", "revert")
checks = fits = 0
rows = []

def design(name):
    a = np.array([1.5, -1., .5, 0., .3, -.7])
    b = np.array([-1., .5, 1., 1., -.7, .5])
    T = np.arange(N + H)
    if name == "stationary":
        q = np.zeros(N + H)
    elif name == "gradual":
        q = np.clip((T - 300) / 260, 0, 1)
    elif name == "early_shift":
        q = (T >= 380).astype(float)
    elif name == "late_shift":
        q = (T >= 540).astype(float)
    else:
        q = ((T >= 380) & (T < N)).astype(float)
    return (1 - q[:, None]) * a + q[:, None] * b

idx = np.arange(N)
for name in scenarios:
    beta = design(name)
    for seed in range(60):
        rng = np.random.default_rng(seed + 81351)
        X = rng.normal(size=(N + H, P))
        noise = rng.normal(size=N + H)
        mu = np.sum(X * beta, axis=1)
        y = mu + noise
        folds = {
            "random": list(KFold(n_splits=5, shuffle=True, random_state=seed).split(idx)),
            "expanding": list(TimeSeriesSplit(n_splits=5, test_size=100, gap=1).split(idx)),
            "recent": list(TimeSeriesSplit(n_splits=5, test_size=40, gap=1).split(idx)),
        }
        scores = {}
        for method, splits in folds.items():
            sq = np.zeros(len(windows))
            used = 0
            for tr, va in splits:
                assert tr.max() < N and va.max() < N and not np.intersect1d(tr, va).size
                checks += 1
                if method != "random":
                    assert tr.max() + 1 < va.min()
                    checks += 1
                for k, w in enumerate(windows):
                    train = np.sort(tr)[-w:] if w else np.sort(tr)
                    model = Ridge(alpha=1.).fit(X[train], y[train])
                    fits += 1
                    pred = model.predict(X[va])
                    assert np.isfinite(pred).all() and train.max() < N
                    checks += 1
                    sq[k] += np.sum((pred - y[va]) ** 2)
                used += len(va)
            scores[method] = sq / used
        observed, conditional = [], []
        for w in windows:
            train = idx[-w:] if w else idx
            model = Ridge(alpha=1.).fit(X[train], y[train])
            fits += 1
            pred = model.predict(X[N:])
            observed.append(np.mean((pred - y[N:]) ** 2))
            assert np.all(beta[N:] == beta[N])
            checks += 1
            conditional.append(np.sum((model.coef_ - beta[N]) ** 2) + model.intercept_ ** 2 + 1)
        observed, conditional = np.asarray(observed), np.asarray(conditional)
        assert np.isfinite(observed).all() and np.all(conditional >= 1)
        checks += 2
        for method, sq in scores.items():
            chosen = int(np.argmin(sq))
            rows.append((name, method, seed, chosen, observed[chosen],
                         conditional[chosen], observed[-1], conditional[-1],
                         conditional[chosen] - conditional.min()))
print("datasets", len(scenarios) * 60, "fits", fits,
      "checks", checks, "method predictions", len(rows))
for name in scenarios:
    for method in methods:
        subset = [r for r in rows if r[:2] == (name, method)]
        x = np.array([r[4:] for r in subset])
        sel = Counter(r[3] for r in subset)
        print(name, method, "windows", [sel[i] for i in range(len(windows))],
              "mean_mse", round(x[:, 0].mean(), 6),
              "median_mse", round(np.median(x[:, 0]), 6),
              "mean_conditional", round(x[:, 1].mean(), 6),
              "full_mse", round(x[:, 2].mean(), 6),
              "full_conditional", round(x[:, 3].mean(), 6),
              "oracle_regret", round(x[:, 4].mean(), 6))
    a = {m: np.array([r[4] for r in rows if r[:2] == (name, m)]) for m in methods}
    d = a["recent"] - a["random"]
    print("paired recent-random", name, round(d.mean(), 6),
          round(d.std(ddof=1) / sqrt(len(d)), 6), "recent wins", int((d < 0).sum()))
```

Expected summary: datasets 300, fits 24000, checks 32100, method predictions 900. All assertions passed.

## Limitations

Chronological validation is suitable for forecasting; recent validation can help only if a changed relationship persists. Synthetic independent Gaussian predictors with known availability, fixed noise and deterministic coefficient trajectories. No autoregressive leakage, multiple horizons, real financial/operational data, continuous refitting. Results do not estimate universal improvements. No upstream defect, submission, merge or endorsement claimed.
