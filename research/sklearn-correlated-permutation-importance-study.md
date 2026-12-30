# Held-out permutation importance with correlated predictors

Independent reproducible machine-learning study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0.

Synthetic regression with one latent signal, three independent nuisance predictors and 1,2,4,8 signal proxies, proxy noise SD 0,0.25,1. 1,024 observations split evenly into train and holdout, 12 seeds per configuration. Random forests; compare MSE increase from individual versus joint signal permutation with same permutation. Executed 144 fits and 13,608 controls.

|Proxies|Noise SD|Baseline MSE|Max individual|Sum individual|Joint|
|---:|---:|---:|---:|---:|---:|
|1|0|1.124849|7.912724|7.912724|7.912724|
|2|0|1.147328|2.372018|4.066285|7.922191|
|4|0|1.146541|0.784588|2.155888|7.883546|
|8|0|1.128368|0.238397|1.043325|8.001337|
|8|.25|1.157463|0.578133|1.508173|7.828000|
|8|1|1.663452|0.528111|2.007818|6.432794|

With eight exact redundant predictors, largest individual importance approximately 3% of joint importance. Joint nuisance control MSE increase 0.016879. Interchangeable predictors can distribute individual importance while retaining substantial collective predictive value.

## Reproduction

```python
import numpy as np
import sklearn
import sys
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from collections import defaultdict

print(sys.version.split()[0], np.__version__, sklearn.__version__)
out = defaultdict(list)
checks = 0
for copies in (1, 2, 4, 8):
    for sd in (0., .25, 1.):
        for seed in range(12):
            rng = np.random.default_rng(56000 + seed)
            n = 1024
            z = rng.normal(size=n)
            X = np.column_stack([z + sd*rng.normal(size=n) for _ in range(copies)]
                                + [rng.normal(size=n) for _ in range(3)])
            y = 2*z + rng.normal(size=n)
            Xtr, Xte = X[:512], X[512:]
            yt, yv = y[:512], y[512:]
            m = RandomForestRegressor(n_estimators=40, max_features=1.,
                min_samples_leaf=4, random_state=seed, n_jobs=1).fit(Xtr, yt)
            baseline = mean_squared_error(yv, m.predict(Xte))
            perm_rng = np.random.default_rng(70000 + seed)
            marginal, joint, control = [], [], []
            for i in range(6):
                p = perm_rng.permutation(len(Xte))
                row = []
                for j in range(Xte.shape[1]):
                    a = Xte.copy()
                    a[:, j] = Xte[p, j]
                    assert np.array_equal(np.sort(a[:, j]), np.sort(Xte[:, j]))
                    assert np.array_equal(a[:, np.arange(Xte.shape[1]) != j],
                                          Xte[:, np.arange(Xte.shape[1]) != j])
                    checks += 2
                    row.append(mean_squared_error(yv, m.predict(a)) - baseline)
                marginal.append(row)
                a = Xte.copy()
                a[:, :copies] = Xte[p, :copies]
                assert np.array_equal(a[:, copies:], Xte[:, copies:])
                checks += 1
                np.testing.assert_allclose(np.cov(a[:, :copies], rowvar=False),
                                           np.cov(Xte[:, :copies], rowvar=False),
                                           rtol=1e-12, atol=1e-12)
                checks += 1
                joint.append(mean_squared_error(yv, m.predict(a)) - baseline)
                b = Xte.copy()
                b[:, copies:] = Xte[p, copies:]
                control.append(mean_squared_error(yv, m.predict(b)) - baseline)
                if copies == 1:
                    assert abs(row[0]-joint[-1]) < 1e-12
                    checks += 1
            marg = np.mean(marginal, axis=0)
            out[copies, sd].append([baseline, max(marg[:copies]), sum(marg[:copies]),
                                    np.mean(joint), np.mean(control), np.mean(marg[copies:])])
print("fits", sum(map(len, out.values())), "checks", checks)
for k, v in out.items():
    print(k, *np.round(np.mean(v, axis=0), 6))
```

Verified summary: fits 144 checks 13608. Output columns baseline MSE, maximum individual signal importance, sum individual signal importance, joint signal, joint nuisance and mean individual nuisance importance.

Limits: dependence, metric and fitted model matter. Joint permutations preserve dependence within the designated group; importances need not be additive. No causal effects, arbitrary cross-group dependence, conditional permutation or real-world data evaluated. No upstream defect, submission, merge or endorsement claimed.
