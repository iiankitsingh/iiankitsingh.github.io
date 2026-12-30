# Polynomial regression: interpolation versus extrapolation

Independent reproducible numerical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0.

Polynomial Ridge degree 1,2,3,5,9, alpha .0001 or 1. Noisy training/validation in [-1,1], noiseless interior and exterior up to ±1.8. Four synthetic functions, 60 seeded repetitions each, training-only expansion/scaling, independent in-domain selection. 2,402 actual fits, 17,842 checks.

|Function|Model|Mean interior MSE|Mean exterior MSE|
|---|---|---:|---:|
|Linear|degree1 alpha .0001|0.000572|0.002031|
|Linear|degree9 alpha .0001|0.003681|55441.76|
|Quadratic|degree2 alpha .0001|0.000842|0.012117|
|Quadratic|degree5 alpha .0001|0.001763|7.000399|
|Quadratic|degree9 alpha .0001|0.003681|55442.58|
|Quadratic|degree9 alpha 1|0.002935|301.36|
|Sine|degree1 alpha .0001|0.171891|4.812097|
|Sine|degree5 alpha .0001|0.001780|18.165330|
|Exp|degree3 alpha .0001|0.001111|0.097294|
|Exp|degree9 alpha .0001|0.003681|55446.99|

Validation-selected:

|Function|Mean interior MSE|Mean exterior MSE|Median exterior MSE|
|---|---:|---:|---:|
|Linear|0.000644|289.15|0.001455|
|Quadratic|0.000961|2817.44|0.021796|
|Sine|0.001956|6086.97|18.264799|
|Exponential|0.001226|2820.67|0.238707|

Occasional severe extrapolation errors produce large mean/median gaps. Noiseless true-degree controls reproduced functions throughout both domains to floating-point tolerance.

## Reproduction

```python
import numpy as np
import sklearn
import sys
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from collections import defaultdict, Counter

print(sys.version.split()[0], np.__version__, sklearn.__version__)
funcs = {"linear": lambda x: 1 + 2*x,
         "quadratic": lambda x: 1 + 2*x + .6*x*x,
         "sine": lambda x: np.sin(3*x), "exp": lambda x: np.exp(x)}
degrees = (1, 2, 3, 5, 9)
alphas = (0.0001, 1.)
out = defaultdict(list)
count = checks = 0
selected = defaultdict(Counter)
for name, f in funcs.items():
    for seed in range(60):
        rng = np.random.default_rng(20261230 + seed)
        train = rng.uniform(-1, 1, 80)
        val = rng.uniform(-1, 1, 80)
        interior = rng.uniform(-1, 1, 400)
        exterior = np.r_[rng.uniform(-1.8, -1, 200), rng.uniform(1, 1.8, 200)]
        yt = f(train) + rng.normal(0, .15, len(train))
        yv = f(val) + rng.normal(0, .15, len(val))
        yi, ye = f(interior), f(exterior)
        assert np.abs(train).max() <= 1
        assert np.abs(val).max() <= 1
        assert np.abs(exterior).min() >= 1
        checks += 1
        records = []
        for degree in degrees:
            for alpha in alphas:
                p = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                                  StandardScaler(), Ridge(alpha=alpha))
                p.fit(train[:, None], yt)
                count += 1
                np.testing.assert_allclose(p[1].mean_,
                    np.mean(train[:, None] ** np.arange(1, degree+1), axis=0),
                    rtol=1e-12, atol=1e-12)
                checks += degree
                pred = [p.predict(a[:, None]) for a in (val, interior, exterior)]
                assert all(np.isfinite(b).all() for b in pred)
                checks += 3
                record = tuple(np.mean((target-b)**2) for target,b in zip((yv, yi, ye), pred))
                records.append((degree, alpha, *record))
                out[name, degree, alpha].append(record)
        choice = min(records, key=lambda v: v[2])
        selected[name][choice[:2]] += 1
        out[name, "selected", None].append(choice[2:])
        out[name, "inside_oracle", None].append(min(records, key=lambda v: v[3])[2:])
        out[name, "outside_oracle", None].append(min(records, key=lambda v: v[4])[2:])
x = np.linspace(-1, 1, 50)
z = np.linspace(-1.8, 1.8, 401)
for degree, f in [(1, funcs["linear"]), (2, funcs["quadratic"])]:
    p = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                      StandardScaler(), LinearRegression())
    p.fit(x[:, None], f(x))
    count += 1
    np.testing.assert_allclose(p.predict(z[:, None]), f(z), rtol=1e-12, atol=1e-12)
    checks += len(z)
print("fits", count, "checks", checks)
for name in funcs:
    print(name, "selections", selected[name])
    for degree, alpha in [(1,.0001),(2,.0001),(3,.0001),(5,.0001),(9,.0001),
                          (9,1.),("selected",None),("inside_oracle",None),("outside_oracle",None)]:
        a = np.array(out[name, degree, alpha])
        print(degree, alpha, "mean", np.round(a.mean(0),8), "median", np.round(np.median(a,0),8))
```

Expected summary: fits 2402 checks 17842.

Limits: four smooth synthetic functions, fixed noise, one polynomial basis and two regularization strengths. Domain-aware validation is necessary when predictors extend beyond observed values. No universal performance claim, upstream defect, submission, endorsement or merge.
