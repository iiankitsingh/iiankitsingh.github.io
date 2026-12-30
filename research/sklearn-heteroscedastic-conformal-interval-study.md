# Split conformal prediction under heteroscedasticity

Independent reproducible statistical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0.

Compare constant-width and feature-adaptive split conformal intervals in synthetic regression with observable group (20% high-noise). Noise SD ratio 1,2,4. Ridge on 600 training rows, 300 separate calibration, 4000 holdout. Estimate group-specific residual scales only from training. 100 repetitions. Executed 300 models, 1,200,000 holdout observations, 2,400,000 intervals and 3,300 checks.

|Ratio|Method|Overall coverage|Low-noise|High-noise|Mean width|
|---:|---|---:|---:|---:|---:|
|1|Constant|90.13%|90.21%|89.83%|3.3184|
|1|Adaptive|90.15%|90.30%|89.55%|3.3236|
|2|Constant|90.12%|95.56%|68.56%|4.0580|
|2|Adaptive|90.14%|90.29%|89.53%|3.9903|
|4|Constant|90.19%|99.41%|53.66%|5.9211|
|4|Adaptive|90.10%|90.24%|89.50%|5.3214|

At ratio 4, adaptation raises high-noise coverage from 53.66% to 89.50%, while reducing overall mean width 10.13%. Adaptive average widths low/high 3.3328 and 13.2035. High-group coverage MCSE 0.64 and 0.269 percentage points for constant and adaptive. Homoskedastic control similar.

## Reproduction

```python
import sys
import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from collections import defaultdict
print(sys.version.split()[0], np.__version__, sklearn.__version__)
alpha = .1
out = defaultdict(list)
checks = 0
def generate(rng, n, ratio):
    g = rng.random(n) < .2
    x = rng.normal(size=n)
    X = np.column_stack([x, g])
    mu = 1 + 2*x - .5*g
    y = mu + rng.normal(size=n)*np.where(g, ratio, 1.)
    return X, y, g
def conformal_q(s):
    k = int(np.ceil((len(s)+1)*(1-alpha)))
    assert 1 <= k <= len(s)
    return np.partition(s, k-1)[k-1]
for ratio in (1., 2., 4.):
    for seed in range(100):
        rng = np.random.default_rng(seed+20261230)
        X, y, g = generate(rng, 600, ratio)
        C, z, h = generate(rng, 300, ratio)
        T, t, j = generate(rng, 4000, ratio)
        fit = Ridge(alpha=1.).fit(X, y)
        r = y-fit.predict(X)
        scale = np.array([np.sqrt(np.mean(r[g == a]**2)) for a in (False, True)])
        assert np.all(scale > 0) and np.isfinite(scale).all()
        checks += 2
        rc = abs(z-fit.predict(C))
        rt = abs(t-fit.predict(T))
        sc = scale[h.astype(int)]
        st = scale[j.astype(int)]
        q0, q1 = conformal_q(rc), conformal_q(rc/sc)
        w0, w1 = np.full(len(T), q0), q1*st
        k = int(np.ceil((len(rc)+1)*(1-alpha)))
        assert np.count_nonzero(rc <= q0) >= k
        assert np.count_nonzero(rc/sc <= q1) >= k
        assert np.isclose(conformal_q(rc/2)*2, q0, rtol=1e-12)
        assert np.all(w0 > 0) and np.all(w1 > 0)
        checks += 5
        for method, w in [('constant', w0), ('adaptive', w1)]:
            pred = fit.predict(T)
            hit = (t >= pred-w) & (t <= pred+w)
            assert np.array_equal(hit, rt <= w)
            assert np.allclose((pred+w)-(pred-w), 2*w)
            checks += 2
            vals = []
            for mask in (np.ones(len(j), bool), ~j, j):
                vals.extend([hit[mask].mean(), (2*w[mask]).mean()])
            out[ratio, method].append(vals)
print('fits', 300, 'heldout', 1200000, 'intervals', 2400000, 'checks', checks)
for key, vals in out.items():
    a = np.array(vals)
    print(key, 'mean', np.round(a.mean(0),6), 'mcse', np.round(a.std(0,ddof=1)/10,6))
```

Expected summary: fits 300 heldout 1200000 intervals 2400000 checks 3300.

Limits: split conformal marginal exchangeability guarantee does not imply subgroup coverage. Synthetic stable Gaussian noise and measured group, no conditional coverage guarantee, distribution shift or real-world claim. No upstream defect, submission, endorsement or merge claimed.
