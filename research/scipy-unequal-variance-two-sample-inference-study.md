# Independent two-sample inference under unequal variances

Independent reproducible study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

Compare pooled Student and Welch t-tests using independent Gaussian samples, unequal size and variance, equal-variance controls, null and alternative mean shift 0.75. 20,000 replicates per configuration. 240,000 sample-pair evaluations, 480,000 tests, 1,200,000 successful explicit formula comparisons.

|Sample sizes|SDs|Pooled null %|Welch null %|Pooled alternative %|Welch alternative %|
|---|---|---:|---:|---:|---:|
|20,20|1,1|5.055|5.035|62.875|62.725|
|10,40|1,1|4.950|4.875|54.805|50.510|
|20,20|1,3|5.480|5.065|18.270|17.390|
|10,40|1,3|0.145|4.845|2.560|24.870|
|10,40|3,1|26.480|5.150|38.500|10.920|
|40,10|1,3|25.850|4.790|38.090|11.055|

Pooled test rejects true null at >5× nominal with higher variance in smaller sample; opposite arrangement makes pooled severely conservative. Welch maintains near-nominal rejection. Alternative rejection is not fairly comparable power if size differs substantially. Monte Carlo SE near 5% ~0.154 percentage points.

## Reproduction

```python
import numpy as np
import scipy
import sys
from scipy.stats import t, ttest_ind

print(sys.version.split()[0], np.__version__, scipy.__version__)
rng = np.random.default_rng(20261230)
R = 20000
checks = 0
for n, m, s1, s2 in [(20,20,1,1), (10,40,1,1), (20,20,1,3),
                     (10,40,1,3), (10,40,3,1), (40,10,1,3)]:
    a = rng.normal(0, s1, (R, n))
    b = rng.normal(0, s2, (R, m))
    for delta in (0., .75):
        y = b + delta
        v1, v2 = a.var(1, ddof=1), y.var(1, ddof=1)
        diff = a.mean(1) - y.mean(1)
        sp = ((n-1)*v1 + (m-1)*v2)/(n+m-2)
        tp = diff/np.sqrt(sp*(1/n+1/m))
        se = v1/n + v2/m
        tw = diff/np.sqrt(se)
        df = se**2/((v1/n)**2/(n-1)+(v2/m)**2/(m-1))
        p = t.sf(abs(tp), n+m-2)*2
        w = t.sf(abs(tw), df)*2
        P = ttest_ind(a, y, axis=1, equal_var=True)
        W = ttest_ind(a, y, axis=1, equal_var=False)
        for actual, expected in ((P.statistic,tp),(P.pvalue,p),
                                 (W.statistic,tw),(W.pvalue,w),(W.df,df)):
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
            checks += R
        print((n,m,s1,s2,delta), "pooled", round(np.mean(p < .05),6),
              "welch", round(np.mean(w < .05),6))
print("datasets", R*12, "tests", R*24, "checks", checks)
```

Expected summary: datasets 240000 tests 480000 checks 1200000.

Limits: Gaussian independent samples, six fixed configurations, null/alternative reuse samples with deterministic shift. No claims for severe nonnormality, dependence or informative missingness. Differences reflect statistical assumptions, not software defect. No upstream submission, endorsement or merge claimed.
