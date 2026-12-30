# Mean confidence intervals under AR(1) serial dependence

Independent reproducible statistical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

Nominal 95% CIs for stationary Gaussian AR(1) mean, marginal variance one: iid Student-t, known-correlation normal interval exact variance, nonoverlapping batch-means Student-t. Exact variance of mean: (n+2 sum_{k=1}^{n−1}(n−k)rho^k)/n^2.

300,000 simulated datasets, 900,000 intervals, 2,100,030 numerical and structural checks. 20,000 replicates/configuration.

|n|rho|iid coverage %|Known-correlation %|Batch means %|
|---:|---:|---:|---:|---:|
|32|−0.5|99.775|94.990|95.710|
|32|0|95.190|95.140|94.870|
|32|0.3|85.585|95.055|94.550|
|32|0.6|66.795|94.925|92.605|
|32|0.9|31.475|94.770|79.020|
|128|−0.5|99.925|94.925|95.765|
|128|0|94.755|94.790|94.905|
|128|0.3|85.525|95.080|94.595|
|128|0.6|66.615|95.130|93.835|
|128|0.9|33.375|95.075|85.340|
|512|−0.5|99.920|94.835|95.275|
|512|0|95.095|95.025|95.020|
|512|0.3|85.380|95.165|94.895|
|512|0.6|67.090|95.165|94.395|
|512|0.9|34.090|94.855|90.535|

n512 rho0.9 design effect 18.64844 relative to iid variance. Batch means improve coverage but retain undercoverage. Negative dependence yields conservative iid intervals. Monte Carlo SE near 95% = 0.154 percentage points.

## Reproduction

```python
import numpy as np
import scipy
from scipy.stats import norm, t
import sys

print(sys.version.split()[0], np.__version__, scipy.__version__)
R = 20000
rng = np.random.default_rng(20261230)
checks = 0
for n, b in [(32, 8), (128, 16), (512, 32)]:
    m = n // b
    for rho in (-.5, 0, .3, .6, .9):
        k = np.arange(1, n)
        v = (n + 2 * np.sum((n-k)*rho**k)) / n**2
        matrix = rho**np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        assert np.isclose(v, matrix.mean(), rtol=1e-12, atol=1e-12)
        checks += 1
        e = rng.normal(size=(R, n))
        x = e.copy()
        for j in range(1, n):
            x[:, j] = rho*x[:, j-1] + np.sqrt(1-rho*rho)*e[:, j]
        X = x.mean(1)
        B = x.reshape(R, m, b).mean(2)
        assert np.allclose(X, B.mean(1), rtol=1e-12, atol=1e-12)
        checks += R
        w = np.stack([
            t.ppf(.975, n-1)*x.std(axis=1, ddof=1)/np.sqrt(n),
            np.full(R, norm.ppf(.975)*np.sqrt(v)),
            t.ppf(.975, m-1)*B.std(axis=1, ddof=1)/np.sqrt(m),
        ], axis=1)
        assert np.isfinite(w).all() and (w > 0).all()
        checks += 2*R*3
        cov = (np.abs(X[:, None]) <= w).mean(0)
        assert abs(cov[1]-.95) < .012
        checks += 1
        print(n, b, rho, "design effect", round(n*v, 5),
              "coverage", *(round(a, 5) for a in cov),
              "mean halfwidth", *(round(a, 5) for a in w.mean(0)))
print("datasets", R*15, "intervals", R*45, "checks", checks)
```

Verified summary: datasets 300000 intervals 900000 checks 2100030.

Limits: large sample alone cannot remedy incorrect independence assumptions; known-correlation reference presumes known variance and rho. Stationary Gaussian AR(1) and fixed blocks only; no nonstationary or long-memory, nonlinear or estimated-correlation models. Independent study; no upstream defect, submission, endorsement or merge claimed.
