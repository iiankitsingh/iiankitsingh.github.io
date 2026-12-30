# Paired versus independent t-tests: correlation, calibration and power

Independent reproducibility study · 2026-12-30

## Research question

How much does ignoring experimental pairing affect statistical significance when measurements within each pair are correlated? SciPy distinguishes [related observations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html) from [independent observations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html).

## Design and findings

Synthetic X,Z ~ independently N(0,1), Y = δ + ρX + √(1−ρ²)Z; Y−X has mean δ and variance 2(1−ρ). Sample size 8,20,50; correlation −.75,0,.5,.9; mean difference 0,.3,.6; 20,000 replicates each. The three effects share random draws within each sample-size/correlation combination.

Representative results at n=20, two-sided α=.05:

| Correlation | Difference | Paired rejection | Welch rejection | Exact paired probability |
|---:|---:|---:|---:|---:|
| −0.75 | 0 | 4.735% | 13.590% | 5.000% |
| −0.75 | 0.3 | 10.395% | 23.450% | 10.467% |
| −0.75 | 0.6 | 27.935% | 47.410% | 27.546% |
| 0 | 0 | 4.860% | 5.020% | 5.000% |
| 0 | 0.3 | 14.775% | 14.930% | 14.700% |
| 0 | 0.6 | 44.065% | 45.575% | 43.708% |
| 0.5 | 0 | 4.895% | 0.800% | 5.000% |
| 0.5 | 0.3 | 25.310% | 8.025% | 24.709% |
| 0.5 | 0.6 | 72.420% | 44.620% | 72.101% |
| 0.9 | 0 | 4.810% | 0.000% | 5.000% |
| 0.9 | 0.3 | 81.090% | 0.740% | 81.207% |
| 0.9 | 0.6 | 99.990% | 40.925% | 99.990% |

At ρ=−.75, Welch falsely rejected 13.59% (95% Wilson interval 13.12–14.07%) versus paired 4.735% (4.45–5.04%). At ρ=.9 and δ=.3 paired rejection was 81.09% (80.54–81.63%) versus Welch .74% (.63–.87%). Alternative rejection rates are not equal-size power because the Welch procedure's actual size changes with correlation.

All 36 paired rejection probabilities agreed with the exact noncentral-t reference within the specified Monte Carlo tolerance. 3,601,152 numerical and pairing-invariance checks passed across 720,000 scenario evaluations.

## Reproduce

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

```python
import platform
import numpy as np
import scipy
from scipy import stats

R = 20000
ALPHA = .05
rng = np.random.default_rng(20261230)
print(platform.python_version(), np.__version__, scipy.__version__)
print("n,rho,delta,paired,welch,exact_paired,paired95lo,paired95hi,welch95lo,welch95hi")

def wilson(k, n):
    z = stats.norm.ppf(.975)
    p = k/n
    den = 1+z*z/n
    c = (p+z*z/(2*n))/den
    h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return c-h, c+h

checks = 0
rows = []
for n in (8, 20, 50):
    for rho in (-.75, 0, .5, .9):
        x = rng.normal(size=(R, n))
        z = rng.normal(size=(R, n))
        for delta in (0, .3, .6):
            y = delta+rho*x+np.sqrt(1-rho*rho)*z
            p = stats.ttest_rel(y, x, axis=1)
            w = stats.ttest_ind(y, x, axis=1, equal_var=False)
            d = y-x
            ts = d.mean(1)/(d.std(1, ddof=1)/np.sqrt(n))
            vx, vy = x.var(1, ddof=1)/n, y.var(1, ddof=1)/n
            tw = (y.mean(1)-x.mean(1))/np.sqrt(vx+vy)
            df = (vx+vy)**2/((vx*vx+vy*vy)/(n-1))
            for a, b in (
                (p.statistic, ts),
                (p.pvalue, 2*stats.t.sf(abs(ts), n-1)),
                (w.statistic, tw),
                (w.df, df),
                (w.pvalue, 2*stats.t.sf(abs(tw), df)),
            ):
                np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
                checks += a.size
            critical = stats.t.ppf(1-ALPHA/2, n-1)
            ncp = delta*np.sqrt(n/(2*(1-rho)))
            exact = (stats.nct.cdf(-critical, n-1, ncp)
                     + stats.nct.sf(critical, n-1, ncp))
            kp = np.count_nonzero(p.pvalue < ALPHA)
            kw = np.count_nonzero(w.pvalue < ALPHA)
            assert abs(kp/R-exact) <= (5*np.sqrt(exact*(1-exact)/R)+.001)
            rev = stats.ttest_rel(y[:32, ::-1], x[:32, ::-1], axis=1)
            np.testing.assert_allclose(rev.pvalue, p.pvalue[:32], rtol=1e-10, atol=1e-12)
            checks += 32
            row = (n, rho, delta, kp/R, kw/R, exact, *wilson(kp, R), *wilson(kw, R))
            rows.append(row)
            print(f"{n},{rho:+.2f},{delta:.1f}," + ",".join(f"{v:.6f}" for v in row[3:]))
print(f"configs={len(rows)} trials={len(rows)*R} comparisons={checks}")
```

Verified execution ended with:

```text
3.12.16 2.3.5 1.17.0
configs=36 trials=720000 comparisons=3601152
```

## Limitations

Independent Gaussian pairs, equal marginal variances, complete observations and fixed correlations only. Does not establish performance under heavy tails, missing observations, clustered pairs or data-dependent test selection. Wilson intervals quantify individual Monte Carlo uncertainty, not simultaneous confidence. This is documented statistical behavior, not a SciPy defect. No upstream patch, issue submission, or peer-reviewed publication is claimed.
