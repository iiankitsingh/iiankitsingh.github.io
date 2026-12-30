# Bootstrap confidence-interval coverage under skewed populations

**Scope:** Independent statistical experiment using synthetic IID observations; not a SciPy defect report or upstream pull request. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

## Design

Compare nominal 95% percentile, basic and bias-corrected accelerated (BCa) bootstrap confidence intervals for the arithmetic mean against a Student-t interval and, for the exponential population only, the exact known-model chi-square pivot. Three populations: normal with mean 1 and SD 1, exponential with scale 1, lognormal with log-mean 0 and log-SD 1 (arithmetic mean exp(0.5)). For each population and sample size 10, 30, 100, draw 1,000 independent samples, with 1,999 bootstrap replicates each. Reuse resamples across the three bootstrap methods for paired comparisons; independent seeded streams for data and resampling.

## Results

| Population | n | Percentile | Basic | BCa | Student t | Exact exponential pivot |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 10 | 89.7% | 89.9% | 89.7% | 94.4% | — |
| Normal | 30 | 94.8% | 94.4% | 94.7% | 95.9% | — |
| Normal | 100 | 95.0% | 95.0% | 95.0% | 95.2% | — |
| Exponential | 10 | 87.2% | 84.1% | 88.6% | 90.8% | 95.6% |
| Exponential | 30 | 91.7% | 90.4% | 92.4% | 92.9% | 94.9% |
| Exponential | 100 | 94.0% | 93.3% | 93.8% | 94.1% | 95.4% |
| Lognormal | 10 | 79.2% | 76.2% | 80.1% | 83.6% | — |
| Lognormal | 30 | 86.0% | 83.2% | 87.3% | 86.4% | — |
| Lognormal | 100 | 91.8% | 89.7% | 91.8% | 91.6% | — |

Total 9,000 trials and 17,991,000 resamples. All 45,000 method-identity checks passed, as did 72 separate closed-form BCa reference checks.

For lognormal n=10, BCa covered 80.1% (95% Wilson Monte Carlo interval 77.51–82.46%); percentile covered 79.2% (76.57–81.60%). The paired difference +0.9 percentage points (Monte Carlo SE 0.67 points) is not decisive. At n=30, lognormal BCa coverage was 87.3% vs basic 83.2%, paired difference +4.1 points (SE 0.95 points). At n=10 exponential, exact known-model coverage was 95.6% (94.14–96.71%).

These results demonstrate finite-sample undercoverage, particularly for the lognormal mean, not a defect in SciPy. BCa is not universally superior. The exact exponential interval depends on the population model being known. The estimates have Monte Carlo uncertainty; they cover only the three IID continuous models, arithmetic mean, fixed finite bootstrap count, and one seeded experiment. They do not establish performance for empirical datasets, dependent samples, or arbitrary distributions.

Primary documentation: [SciPy 1.17.0 bootstrap](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.bootstrap.html).

## Reproduce

Save the following as coverage.py and run using Python with the stated versions. No external data or network calls.

```python
import numpy as np
import scipy
from scipy.stats import bootstrap, t, chi2
from math import sqrt, exp
import platform

R = 1000
B = 1999
SIZES = (10, 30, 100)
DIST = ("normal", "exponential", "lognormal")
METHODS = ("percentile", "basic", "BCa", "t", "exact-exp")
SEED = 26301230


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    d = 1 + z*z/n
    h = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    c = (p + z*z/(2*n))/d
    return c-h, c+h


def sample(rng, dist, n):
    if dist == "normal":
        return rng.normal(1, 1, n), 1.
    if dist == "exponential":
        return rng.exponential(1, n), 1.
    return rng.lognormal(0, 1, n), exp(.5)


def run():
    print("python", platform.python_version(),
          "numpy", np.__version__, "scipy", scipy.__version__,
          "seed", SEED, "trials", R, "resamples", B)
    print("dist,n,method,covered,lower-miss,upper-miss,"
          "coverage,Wilson-low,Wilson-high,median-width")
    nchecks = 0
    for d, ds in enumerate(DIST):
        for n in SIZES:
            s, b = np.random.SeedSequence([SEED, d, n]).spawn(2)
            data = np.random.default_rng(s)
            rb = np.random.default_rng(b)
            intervals = {
                m: [] for m in METHODS if
                m != "exact-exp" or ds == "exponential"
            }
            exact_lo, exact_hi = chi2.ppf([.025, .975], 2*n)
            q = t.ppf(.975, n-1)
            for _ in range(R):
                x, mu = sample(data, ds, n)
                mean = x.mean()
                p = bootstrap((x,), np.mean, n_resamples=B,
                              method="percentile", rng=rb)
                quant = np.quantile(
                    p.bootstrap_distribution, [.025, .975]
                )
                basic = bootstrap(
                    (x,), np.mean, n_resamples=0,
                    method="basic", bootstrap_result=p, rng=rb
                )
                bca = bootstrap(
                    (x,), np.mean, n_resamples=0,
                    method="BCa", bootstrap_result=p, rng=rb
                )
                np.testing.assert_allclose(
                    p.confidence_interval, quant, rtol=1e-13, atol=1e-14
                )
                np.testing.assert_allclose(
                    basic.confidence_interval, 2*mean-quant[::-1],
                    rtol=1e-13, atol=1e-14
                )
                np.testing.assert_allclose(
                    p.standard_error,
                    p.bootstrap_distribution.std(ddof=1), rtol=1e-13
                )
                np.testing.assert_array_equal(
                    p.bootstrap_distribution, basic.bootstrap_distribution
                )
                np.testing.assert_array_equal(
                    p.bootstrap_distribution, bca.bootstrap_distribution
                )
                nchecks += 5
                for method, res in (
                    ("percentile", p), ("basic", basic), ("BCa", bca)
                ):
                    intervals[method].append(tuple(res.confidence_interval))
                h = q*x.std(ddof=1)/sqrt(n)
                intervals["t"].append((mean-h, mean+h))
                if ds == "exponential":
                    intervals["exact-exp"].append(
                        (2*x.sum()/exact_hi, 2*x.sum()/exact_lo)
                    )
            cov = {}
            for method, values in intervals.items():
                a = np.asarray(values)
                assert np.isfinite(a).all() and np.all(a[:, 0] <= a[:, 1])
                low_miss = a[:, 0] > mu
                high_miss = a[:, 1] < mu
                valid = ~(low_miss | high_miss)
                cov[method] = valid.astype(int)
                k = int(valid.sum())
                l, u = wilson(k, R)
                print(
                    f"{ds},{n},{method},{k},{low_miss.sum()},"
                    f"{high_miss.sum()},{k/R:.4f},{l:.4f},{u:.4f},"
                    f"{np.median(a[:,1]-a[:,0]):.6f}"
                )
            for other in ("percentile", "basic", "t"):
                delta = cov["BCa"] - cov[other]
                se = delta.std(ddof=1)/sqrt(R)
                print(
                    f"paired BCa-minus-{other} {ds} n={n}: "
                    f"{delta.mean():+.4f} (MC se={se:.4f})"
                )
    print("method identity checks passed", nchecks)


if __name__ == "__main__":
    run()
```

### Independent closed-form BCa reference check

```python
import numpy as np
from scipy.stats import bootstrap, norm

rng = np.random.default_rng(20261230)
count = 0
for dist in (rng.normal, rng.exponential, rng.lognormal):
    for n in (10, 30, 100):
        for i in range(8):
            x = dist(size=n)
            m = x.mean()
            res = bootstrap(
                (x,), np.mean, n_resamples=1999, method="BCa", rng=rng
            )
            boot = res.bootstrap_distribution
            v = x - m
            a = np.sum(v**3)/(6*np.sum(v**2)**1.5)
            z0 = norm.ppf(
                (np.count_nonzero(boot < m) + np.count_nonzero(boot <= m))
                / (2*len(boot))
            )
            z = norm.ppf([.025, .975])
            prob = norm.cdf(z0 + (z0+z)/(1-a*(z0+z)))
            ci = np.quantile(boot, prob)
            np.testing.assert_allclose(
                ci, res.confidence_interval, rtol=2e-12, atol=2e-12
            )
            count += 1
print("Independent BCa closed-form checks passed", count)
```
