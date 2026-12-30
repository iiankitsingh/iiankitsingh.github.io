# Mann–Whitney inference with tied observations: exact-permutation comparison

Independent statistical reproducibility study · 2026-12-30

## Design

Compare exact conditional allocation of observed pooled ranks, SciPy Mann–Whitney U asymptotic with tie and continuity corrections, SciPy exact method using an untied reference distribution, and rank-sum normal approximation without tie handling. Two-sided nominal 5% threshold. Independent equal-sized groups (4,6,8) drawn under identical null distributions: uniform 2,3,5 categories or standard normal. 2,500 Monte Carlo trials per scenario, 30,000 total. Enumerate every assignment of pooled observations to groups.

## Results

Rejection counts per 2,500 trials:

| Group size | Categories | Conditional permutation | Asymptotic | Exact untied | Rank-sum |
|---:|---:|---:|---:|---:|---:|
|4|2|21|21|21|21|
|4|3|22|69|22|69|
|4|5|31|72|31|95|
|4|Continuous|64|64|64|131|
|6|2|14|87|14|14|
|6|3|52|89|59|63|
|6|5|82|97|73|94|
|6|Continuous|99|99|99|99|
|8|2|64|69|64|64|
|8|3|73|114|69|69|
|8|5|101|99|94|94|
|8|Continuous|134|102|134|134|

At group size 6 with binary observations, conditional permutation rejected .56% versus asymptotic 3.48%. At n=4 with five categories, permutation 1.24% versus 2.88% asymptotic and 3.80% rank-sum. Small discrete distributions may not have an attainable rejection boundary with exactly 5% probability; approximate methods can differ without exceeding nominal significance overall.

69,181 checks passed, including exhaustive SciPy permutation agreement on 48 fixtures and exact-untied agreement for 7,500 continuous trials. Two identical executions.

## Reproduce

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

```python
import platform
from itertools import combinations
import numpy as np
import scipy
from scipy import stats

R = 2500
rng = np.random.default_rng(20261230)
all_rows = []
checks = 0
for n in (4, 6, 8):
    idx = np.array(list(combinations(range(2*n), n)))
    cache = {}
    for levels in (2, 3, 5, 0):
        if levels:
            x = rng.integers(0, levels, (R, n))
            y = rng.integers(0, levels, (R, n))
        else:
            x = rng.normal(size=(R, n))
            y = rng.normal(size=(R, n))
        both = np.c_[x, y]
        r2 = (2 * stats.rankdata(both, axis=1)).astype(int)
        u2 = r2[:, :n].sum(1) - n*(n+1)
        direct = (2 * (x[:, :, None] > y[:, None, :]).sum((1, 2))
                  + (x[:, :, None] == y[:, None, :]).sum((1, 2)))
        np.testing.assert_array_equal(u2, direct)
        checks += R
        asym = stats.mannwhitneyu(x,y,axis=1,method="asymptotic").pvalue
        exact = stats.mannwhitneyu(x,y,axis=1,method="exact").pvalue
        rs = stats.ranksums(x,y,axis=1).pvalue
        p = np.empty(R)
        s = np.sort(r2, axis=1)
        for i, row in enumerate(s):
            key = tuple(row)
            if key not in cache:
                us = np.sort(row[idx].sum(1) - n*(n+1))
                np.testing.assert_array_equal(us, 2*n*n-us[::-1])
                cache[key] = us
                checks += 1
            us = cache[key]
            lo = np.searchsorted(us,u2[i],side="right")
            hi = len(us)-np.searchsorted(us,u2[i],side="left")
            p[i] = min(1,2*min(lo,hi)/len(us))
        perm = stats.mannwhitneyu(x[:4],y[:4],axis=1,
                method=stats.PermutationMethod(n_resamples=np.inf)).pvalue
        np.testing.assert_allclose(p[:4],perm,atol=1e-15)
        checks += 4
        if levels == 0:
            np.testing.assert_allclose(p,exact,atol=1e-15)
            checks += R
        assert np.all((p>=0)&(p<=1))
        checks += R
        reject = [int(np.sum(a<=.05)) for a in (p,asym,exact,rs)]
        all_rows.append((n,levels,*reject))
print(platform.python_version(),np.__version__,scipy.__version__)
print("n levels permutation asymptotic exact_untied ranksums (out of",R,")")
for row in all_rows: print(*row)
print("trials",len(all_rows)*R,"checks",checks)
```

Verified output:

```text
3.12.16 2.3.5 1.17.0
n levels permutation asymptotic exact_untied ranksums (out of 2500 )
4 2 21 21 21 21
4 3 22 69 22 69
4 5 31 72 31 95
4 0 64 64 64 131
6 2 14 87 14 14
6 3 52 89 59 63
6 5 82 97 73 94
6 0 99 99 99 99
8 2 64 69 64 64
8 3 73 114 69 69
8 5 101 99 94 94
8 0 134 102 134 134
trials 30000 checks 69181
```

## Limitations

Independent identically distributed null samples, not power under alternatives. Equal small group sizes, uniform ordinal distributions and normal observations. At true rejection probability .05, 2500 Monte Carlo trials have standard error about .44 percentage points. Documented statistical distinctions, not a SciPy defect. No upstream contribution or peer-reviewed publication claimed.
