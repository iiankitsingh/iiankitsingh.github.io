# Rank-one multivariate Student t CDF: independent interval-oracle audit

**December 30, 2026 (IST)** · Independent replication of [SciPy issue #27377](https://github.com/scipy/scipy/issues/27377), originally reported by [bashtage](https://github.com/bashtage). This is a portfolio research note, not a submitted or merged upstream patch.

## Method

A rank-one Student t vector with shape matrix vvᵀ can be represented as X = loc + vT, where T is a scalar Student t variate with the same degrees of freedom. Every rectangular constraint maps to a scalar interval, reversing endpoints for negative loadings. Their intersection gives the reference probability from the univariate Student t CDF (survival-function differences in the positive tail); disjoint intervals have exactly zero probability. This analytical reduction is independent of the multivariate integration routine, though the univariate evaluation is itself numerical.

Five signed loading patterns in dimensions 2–4, six rectangle families, three degrees of freedom (1, 5, 30), and three independently seeded integration calls yielded 270 evaluations across 90 distinct cases. The normal distribution using the same geometry provides 30 separate controls. Environment: Linux x86-64, Python 3.12.16, SciPy 1.17.0, NumPy 2.3.5. Maximum integration budget 20,000 points. Two runs produced identical aggregate output. The comparison threshold is an absolute discrepancy greater than 0.005, not machine precision.

## Results

| Rectangle family | Calls | Within 0.005 | Outside 0.005 | Maximum absolute discrepancy |
|---|---:|---:|---:|---:|
| Upper latent bound | 45 | 0 | 45 | 0.295822 |
| Symmetric | 45 | 0 | 45 | 0.508972 |
| Positive tail | 45 | 0 | 45 | 0.044653 |
| Nested bounds | 45 | 0 | 45 | 0.321203 |
| Empty intersection | 45 | 3 | 42 | 0.015149 |
| Half-line | 45 | 0 | 45 | 0.265625 |
| **Total** | **270** | **3** | **267** | **0.508972** |

All 30 normal controls are within the same threshold. All Student t estimates were finite. Median absolute discrepancy was 0.130602. For df 1, 5 and 30 respectively, 87, 90 and 90 of 90 seeded calls exceeded the threshold. For the reporter's duplicate-coordinate example (df 5, upper bound 1, seed 7), the result was 0.6885441215 against 0.8183912662 from the scalar t reference. The normal comparison agreed at 0.8413447461.

This extends the existing report across signed/scaled factors, finite rectangles, disjoint intervals and repeated seeds. The study does not establish the detailed integration root cause, validate a proposed patch, test general rank-deficient matrices of rank >1, or establish behavior in the current source branch or other releases. It is not a new discovery. The scalar reduction is applicable to the rank-one model only.

## Reproduce

With the versions listed above, save the following as `audit.py` and run `python audit.py` twice. Only synthetic numerical data are used.

```python
import json, platform
import numpy as np
import scipy
from scipy.stats import t, norm, multivariate_t, multivariate_normal

# For X = loc + v*T, each rectangular bound gives an interval for T.
def latent_interval(v, loc, lo, hi):
    endpoints = np.stack(((lo-loc)/v, (hi-loc)/v))
    return np.min(endpoints, axis=0).max(), np.max(endpoints, axis=0).min()

def probability(dist, a, b):
    if b <= a:
        return 0.0
    return float(dist.sf(a)-dist.sf(b) if a >= 0 else dist.cdf(b)-dist.cdf(a))

vectors = [[1,1], [1,-1], [1,2], [-2,1,0.5], [1,-0.5,2,-1]]
seeds = [7, 17, 101]
records = []
for vi, values in enumerate(vectors):
    v = np.array(values, dtype=float)
    d = len(v)
    loc = np.arange(d, dtype=float)/4
    fixtures = {
        "upper_eta": (np.full(d, -np.inf), np.full(d, 1.0)),
        "symmetric": (np.full(d, -1.), np.full(d, 1.)),
        "tail": (np.full(d, 2.), np.full(d, 3.)),
        "nested": (-1.5+np.arange(d)/4, 1.5-np.arange(d)/4),
        "empty": (np.array([-2., 1.] + [-2.]*(d-2)), np.array([0., 2.] + [2.]*(d-2))),
        "halfline": (np.full(d, -np.inf), np.full(d, 0.0)),
    }
    for label,(a_arr,b_arr) in fixtures.items():
        endpoints=np.stack((loc+v*a_arr,loc+v*b_arr))
        lo,hi=np.min(endpoints,axis=0),np.max(endpoints,axis=0)
        a,b=latent_interval(v,loc,lo,hi)
        # Normal distribution uses the same rank-one support geometry.
        expected_normal=probability(norm,a,b)
        normal=float(multivariate_normal.cdf(hi,mean=loc,cov=np.outer(v,v),
              allow_singular=True,maxpts=20000,lower_limit=lo,rng=np.random.default_rng(7)))
        for df in [1,5,30]:
            expected=probability(t(df),a,b)
            for seed in seeds:
                observed=float(multivariate_t.cdf(hi,loc=loc,shape=np.outer(v,v),
                    df=df,allow_singular=True,lower_limit=lo,maxpts=20000,
                    random_state=np.random.default_rng(seed)))
                records.append(dict(vector=vi,fixture=label,df=df,seed=seed,
                    expected=expected,observed=observed,normal=normal,
                    normal_expected=expected_normal))
# Compare at a practical absolute tolerance, not integration precision.
def summarize(rows):
    diff=np.array([abs(r["observed"]-r["expected"]) for r in rows])
    return dict(n=len(rows),within_005=int(np.sum(diff<=0.005)),
                outside_005=int(np.sum(diff>0.005)),nonfinite=int(np.sum(~np.isfinite(diff))),
                max_abs=float(np.nanmax(diff)),median_abs=float(np.nanmedian(diff)))
result=dict(python=platform.python_version(),platform=platform.machine(),scipy=scipy.__version__,
    numpy=np.__version__,total=summarize(records),
    by_fixture={k:summarize([r for r in records if r["fixture"]==k]) for k in fixtures},
    by_df={str(df):summarize([r for r in records if r["df"]==df]) for df in [1,5,30]},
    normal_controls=dict(n=30,within_005=sum(abs(r["normal"]-r["normal_expected"])<=0.005 for r in records if r["seed"]==7 and r["df"]==1)),
    example=next(r for r in records if r["vector"]==0 and r["fixture"]=="upper_eta" and r["df"]==5 and r["seed"]==7))
print(json.dumps(result, indent=2,sort_keys=True))

```
