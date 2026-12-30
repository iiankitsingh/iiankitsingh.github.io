# Missingness indicators under changing observation mechanisms

Independent reproducible machine-learning study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0.

Synthetic regression y=2x0+x1+2u+noise with independent Gaussian predictors and latent u. Only x0 missing: MCAR probability .4; positive probability .75 if u>0 else .05; negative reverses. Ridge with median imputation with/without indicator, training 600, separate heldout 2000, training-only preprocessing. 80 seeds. 320 fitted pipelines, 480 heldout datasets, 6,560 assertions.

|Training|Evaluation|Median MSE|Indicator MSE|Indicator wins|
|---|---|---:|---:|---:|
|MCAR|MCAR|6.706907|6.708728|39/80|
|MCAR|Positive|6.683071|6.668321|44/80|
|MCAR|Negative|6.640682|6.661174|36/80|
|Positive|MCAR|6.710213|7.972151|0/80|
|Positive|Positive|6.680078|5.353325|80/80|
|Positive|Negative|6.644654|10.471864|0/80|

Stable informative mechanism lowers MSE 19.86% (paired difference −1.326753, MCSE .023703); reversed mechanism increases 57.60% (difference 3.827210, MCSE .049868). Missingness rate remained ~40%, masking relationship change.

## Reproduction

```python
import sklearn
import numpy as np
import sys
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from collections import defaultdict

print(sys.version.split()[0], np.__version__, sklearn.__version__)
def generate(rng, n, mode):
    x = rng.normal(size=(n, 3))
    u = rng.normal(size=n)
    y = 2*x[:, 0] + x[:, 1] + 2*u + rng.normal(size=n)
    if mode == "MCAR":
        pr = np.full(n, .4)
    elif mode == "positive":
        pr = np.where(u > 0, .75, .05)
    else:
        pr = np.where(u > 0, .05, .75)
    missing = rng.random(n) < pr
    z = x.copy()
    z[missing, 0] = np.nan
    return z, y, missing, x

out = defaultdict(list)
checks = fits = 0
for seed in range(80):
    for trainmode in ("MCAR", "positive"):
        rng = np.random.default_rng(seed + 20261230)
        x, y, m, truth = generate(rng, 600, trainmode)
        models = []
        for ind in (False, True):
            pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=ind), Ridge(alpha=1))
            pipe.fit(x, y)
            fits += 1
            assert np.allclose(pipe[0].statistics_, np.nanmedian(x, axis=0))
            checks += 3
            a = pipe[0].transform(x)
            assert np.array_equal(a[:, 1:3], x[:, 1:3])
            assert np.all(a[m, 0] == np.nanmedian(x[:, 0]))
            assert np.array_equal(a[~m, 0], x[~m, 0])
            checks += 3
            if ind:
                assert a.shape[1] == 4 and np.array_equal(a[:, 3], m)
            else:
                assert a.shape[1] == 3
            checks += 1
            models.append(pipe)
        for testmode in ("MCAR", "positive", "negative"):
            z, t, mm, complete = generate(rng, 2000, testmode)
            err = []
            for p in models:
                a = p[0].transform(z)
                assert np.all(a[mm, 0] == p[0].statistics_[0])
                assert np.array_equal(a[~mm, 0], complete[~mm, 0])
                assert np.array_equal(a[:, 1:3], complete[:, 1:3])
                checks += 3
                if a.shape[1] == 4:
                    assert np.array_equal(a[:, 3], mm)
                    checks += 1
                pred = p.predict(z)
                assert np.isfinite(pred).all()
                checks += 1
                err.append([mean_squared_error(t, pred),
                            mean_squared_error(t[mm], pred[mm]),
                            mean_squared_error(t[~mm], pred[~mm])])
            out[trainmode, testmode].append([mm.mean(), *err[0], *err[1], err[1][0] - err[0][0]])
print("fits", fits, "datasets", sum(len(v) for v in out.values()), "checks", checks)
for k, v in out.items():
    mat = np.array(v)
    print(k, "means", np.round(mat.mean(axis=0), 6),
          "paired MCSE", round(mat[:, -1].std(ddof=1) / np.sqrt(len(mat)), 6),
          "indicator wins", int((mat[:, -1] < 0).sum()))
```

Verified summary: fits 320 datasets 480 checks 6560. Columns: missingness rate, baseline overall/missing/observed MSE, indicator overall/missing/observed MSE, paired difference.

Limits: indicators capture predictive information but potentially unstable observation patterns. Synthetic data, one missing feature, constructed latent association; no causal or universal real-world claim. No upstream defect, submission, endorsement or merge claimed.
