# NumPy weighted covariance: effective sample size and normalization

Independent reproducible numerical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5.

For frequency weights f, analytical weights a and w=f*a, degrees-of-freedom correction d gives normalization D=sum(w)−d*sum(w*a)/sum(w). Analytic-only effective sample size ESS=sum(a)^2/sum(a^2). Frequency weights represent repeated observations; analytic weights represent relative observation importance.

Executed 4,000 exact Fraction cases, 12,000 small-case comparisons, 60,000 Monte Carlo comparisons across 30,000 dataset/configurations. All 72,000 comparisons passed.

Observations [0,1,4], weights [1,2,4]:

|Interpretation|ddof 0|ddof 1|
|---|---:|---:|
|Frequency|2.816327|3.285714|
|Analytical|2.816327|4.928571|

10,000 independent 32-observation standard-normal datasets per configuration (same seeded samples reused across weight configurations):

|ESS|Mean ddof0|Theory ddof0|Mean ddof1|SD ddof1|
|---:|---:|---:|---:|---:|
|32|0.968711|0.968750|0.999959|0.253147|
|10.803738|0.904112|0.907439|0.996334|0.424315|
|1.710797|0.412943|0.415477|0.993902|0.634367|

Correction recovers approximately unbiased estimates under this iid model, but concentrated weights substantially increase estimator variability.

## Reproduction

```python
import sys
import numpy as np
from fractions import Fraction as F
from itertools import product

print(sys.version.split()[0], np.__version__)
def oracle(x, f, a, d):
    w = [fi * ai for fi, ai in zip(f, a)]
    v1 = sum(w)
    v2 = sum(wi * ai for wi, ai in zip(w, a))
    mu = sum(F(wi) * xi for xi, wi in zip(x, w)) / v1
    return sum(F(wi) * (xi - mu) ** 2 for xi, wi in zip(x, w)) / (v1 - F(d * v2, v1))
checks = cases = 0
for x in product(range(-2, 3), repeat=3):
    for f in [(1, 1, 1), (2, 3, 1), (0, 2, 3), (3, 1, 4)]:
        for a in [(1, 1, 1), (1, 2, 4), (4, 2, 1), (5, 1, 2)]:
            for d in (0, 1):
                expected = oracle(x, f, a, d)
                got = np.cov(x, fweights=f, aweights=a, ddof=d)
                assert np.isclose(got, float(expected), rtol=1e-12, atol=1e-12)
                checks += 1
                repeated = np.repeat(x, f)
                repeated_a = np.repeat(a, f)
                assert np.isclose(got, np.cov(repeated, aweights=repeated_a, ddof=d),
                                  rtol=1e-12, atol=1e-12)
                checks += 1
                assert np.isclose(got, np.cov(x, fweights=f, aweights=np.array(a)*11, ddof=d),
                                  rtol=1e-12, atol=1e-12)
                checks += 1
                cases += 1
print("exact cases", cases, "checks", checks)
rng = np.random.default_rng(20261230)
n = 32
reps = 10000
x = rng.standard_normal((reps, n))
for a in [np.ones(n), np.r_[np.full(4, 10.), np.ones(n-4)], np.r_[100., np.ones(n-1)]]:
    ess = a.sum() ** 2 / (a @ a)
    m = x @ a / a.sum()
    raw = ((x - m[:, None]) ** 2) @ a / a.sum()
    adj = raw * ess / (ess - 1)
    vals = np.array([np.cov(row, aweights=a, ddof=1) for row in x])
    vals0 = np.array([np.cov(row, aweights=a, ddof=0) for row in x])
    assert np.allclose(vals, adj, rtol=1e-12, atol=1e-12)
    assert np.allclose(vals0, raw, rtol=1e-12, atol=1e-12)
    checks += 2 * reps
    print("ESS", round(ess, 6), "mean ddof0/1", round(raw.mean(), 6), round(adj.mean(), 6),
          "theory ddof0", round(1 - 1/ess, 6), "sd ddof1", round(adj.std(ddof=1), 6))
print("all comparisons", checks)
v = np.array([0., 1., 4.])
w = np.array([1, 2, 4])
print("f/a ddof=1", np.cov(v, fweights=w, ddof=1), np.cov(v, aweights=w, ddof=1),
      "ddof0", np.cov(v, fweights=w, ddof=0))
```

Verified summary: exact cases 4000 checks 12000; all comparisons 72000.

Limitations: report meaning of weights and ESS. Deterministic nonnegative weights and independent Gaussian observations; unbiasedness not necessarily generalizable to survey designs, correlated data, or data-dependent weights. Scalar covariance only. No upstream defect, submission, endorsement, or merge claimed.
