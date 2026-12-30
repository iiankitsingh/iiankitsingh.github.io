# Testing equal means under unequal variances: studentized permutation versus raw permutation

Independent simulation study, December 2026. No upstream library defect or empirical population finding is claimed.

## Objective

A two-sample permutation test of raw differences in means assumes exchangeability for exact finite-sample inference. Equality of means alone does not ensure exchangeability when variances differ. Studentization (dividing the difference by the group-specific estimated standard error) can improve asymptotic calibration, but does not guarantee small-sample validity. Compare standard two-sided raw-mean permutation, Welch-statistic permutation, and asymptotic Welch-Satterthwaite t-test as implemented by SciPy.

## Design

Eight null scenarios: independent normal or centered exponential populations (both mean zero, base variance one), group sizes 10/40 or 25/25, standard deviation ratios 3/1, 1/3, or 1/1 as listed. Generate 3,000 datasets per scenario, compute 399 uniform random label permutations with replacement and a plus-one Monte Carlo p-value for each of the two permutation statistics. A single randomly generated permutation collection per scenario is shared across datasets; rates therefore describe independent datasets conditional on that collection, not independent repeated permutation collections. Recompute group means and unbiased sample variances for every allocation. Reject at p≤0.05.

## Results

| Population family | Group sizes | SDs | Raw permutation rejection | Studentized permutation rejection | Welch t-test rejection |
|---|---:|---:|---:|---:|---:|
| normal | 10/40 | 3/1 | 0.25600 | 0.05967 | 0.05167 |
| normal | 10/40 | 1/3 | 0.00167 | 0.03800 | 0.04767 |
| normal | 25/25 | 3/1 | 0.05267 | 0.05267 | 0.04700 |
| normal | 10/40 | 1/1 | 0.05167 | 0.05033 | 0.05067 |
| centered exponential | 10/40 | 3/1 | 0.28567 | 0.10633 | 0.09600 |
| centered exponential | 10/40 | 1/3 | 0.00800 | 0.02900 | 0.04800 |
| centered exponential | 25/25 | 3/1 | 0.07133 | 0.07133 | 0.06667 |
| centered exponential | 10/40 | 1/1 | 0.04700 | 0.04067 | 0.06100 |

With normal populations and a more variable small group (10 observations, SD 3 versus 40 observations, SD 1), raw permutation falsely rejected 25.6% of datasets. Studentization reduced false rejections to 5.967%; Welch to 5.167%. Reversing the variance imbalance made raw permutation excessively conservative (0.167%), while studentized and Welch rejection were 3.8% and 4.767%.

For centered exponential populations with the same high-variance small group, studentized permutation still rejected 10.633% and Welch 9.6%, despite a nominal 5% test. Neither method is universally calibrated for small skewed samples. Balanced groups make the raw and studentized permutation orderings coincide for these data; equal sample size alone does not imply exchangeability. The equal-variance normal scenario is a useful exchangeable control. Sampling standard error at a 5% rate conditional on the permutations is about 0.4 percentage points.

## Verification

Two separate executions produced identical output with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Each used 24,000 datasets, 9,576,000 permuted label allocations evaluated by both statistics, and 51,960 explicit checks including scalar direct group means, SciPy Welch statistics, mask cardinality and p-value domains. The number of random permutations is limited, and the common random permutations introduce an additional Monte Carlo component not measured by the conditional standard error. Results are limited to the distributions, sample sizes, and variance ratios specified. No conclusions for observational causal effects, dependent data, or arbitrary heavy-tailed populations are asserted.

Reference: [Chung and Romano, Exact and asymptotically robust permutation tests](https://arxiv.org/abs/1304.5939), Annals of Statistics (2013).

## Reproduce

Save as `study.py` and execute with the pinned versions (single BLAS thread used in this run).

```python
import numpy as np, scipy, sys
from scipy.stats import ttest_ind
rng=np.random.default_rng(20261231)
R,B=3000,399
checks=0
for family in ('normal','centered exponential'):
 for n,m,s1,s2 in ((10,40,3,1),(10,40,1,3),(25,25,3,1),(10,40,1,1)):
    draw=lambda shape: rng.normal(size=shape) if family=='normal' else rng.exponential(size=shape)-1
    a=s1*draw((R,n));b=s2*draw((R,m))
    x=np.concatenate([a,b],axis=1)
    mask=np.zeros((n+m,B))
    for j in range(B):mask[rng.permutation(n+m)[:n],j]=1
    assert np.all(mask.sum(axis=0)==n)
    checks+=B
    ca=x@mask; cb=x.sum(axis=1,keepdims=True)-ca
    qa=x**2@mask;qb=(x**2).sum(axis=1,keepdims=True)-qa
    diff=ca/n-cb/m
    sa=(qa-ca**2/n)/(n-1);sb=(qb-cb**2/m)/(m-1)
    stat=diff/np.sqrt(sa/n+sb/m)
    obs=a.mean(axis=1)-b.mean(axis=1)
    welch=ttest_ind(a,b,axis=1,equal_var=False)
    # Random permutation labels are shared across examples in each scenario;
    # trials are independent conditional on the sampled permutation collection.
    raw=(1+(np.abs(diff)>=np.abs(obs[:,None])-1e-12).sum(axis=1))/(B+1)
    stud=(1+(np.abs(stat)>=np.abs(welch.statistic[:,None])-1e-12).sum(axis=1))/(B+1)
    for i in range(6):
        for j in range(8):
            z=x[i,mask[:,j].astype(bool)];w=x[i,~mask[:,j].astype(bool)]
            np.testing.assert_allclose(diff[i,j],z.mean()-w.mean(),atol=1e-12)
            np.testing.assert_allclose(stat[i,j],ttest_ind(z,w,equal_var=False).statistic,atol=1e-12)
            checks+=2
    assert np.all((raw>0)&(raw<=1)&(stud>0)&(stud<=1))
    checks+=2*R
    print(f"| {family} | {n}/{m} | {s1}/{s2} | {(raw<=.05).mean():.5f} | {(stud<=.05).mean():.5f} | {(welch.pvalue<=.05).mean():.5f} |")
print("Python",sys.version.split()[0],"NumPy",np.__version__,"SciPy",scipy.__version__,"datasets",8*R,"permutation evaluations",8*R*B,"checks",checks)

```
