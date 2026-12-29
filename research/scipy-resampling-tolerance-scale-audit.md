# SciPy resampling tolerance: a positive-scale invariance audit

**Independent research note — 29 December 2026.** This is not an upstream pull request, an accepted fix, or a claim of original discovery of the zero-correlation problem.

## Question and source

[Issue #27238](https://github.com/scipy/scipy/issues/27238) reports that floating-point rounding around zero can distort exact Pearson permutation p-values. [PR #27239](https://github.com/scipy/scipy/pull/27239), by Rohan Phalake, proposes replacing the relative tolerance by a floor of 100 machine epsilons (with a finite-value guard) in both permutation and Monte Carlo testing. Reviewed diff at head `482d616604b2a410de0503b5c8a5788ef3700091`.

Does this generic tolerance floor preserve p-values when the statistic is multiplied by a positive constant? Exact comparisons should preserve the ordering and ties in this setting.

## Method

CPU Linux x86-64, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. The installed SciPy functions use the same relative comparison expression as the reviewed diff. I applied only the proposed replacement to the installed functions in an isolated in-memory namespace, leaving the installation untouched. This is a **tolerance-expression experiment**, not a build or test of the full PR revision.

Six synthetic pairs of three integer observations; exact enumeration of all 20 group assignments establishes the oracle independently. Each statistic is an integer difference of sums multiplied by a positive power of two. Eleven scales, two dtypes, and three alternatives give 396 tests. The null arrays were identical before and after the replacement.

## Results

| Check | Existing relative tolerance | Proposed floor |
|---|---:|---:|
| Exact permutation tests matching oracle, float32 | 198/198 | 94/198 |
| Exact permutation tests matching oracle, float64 | 198/198 | 146/198 |
| Total | 396/396 | 240/396 |
| Exactly zero Pearson correlation: permutations of reported data with p=1 | 5/18 | 18/18 |

The floor therefore resolves the reported Pearson example across all 18 distinct zero-correlation arrangements, but changes 156 of the 396 exact-oracle permutation results using generic scaled statistics.

Example: groups `[4,5,6]` and `[0,1,2]`, statistic difference of sums multiplied by `2**-64`, float64, two-sided. Exact p-value is **0.1**; existing function returns 0.1; the new tolerance returns 1.0. Changes first appear in this grid at exponent -20 for float32 and -50 for float64. For each dtype, all tested alternatives at scale 1 agree with the oracle.

With seeded normal Monte Carlo draws (999 samples, 66 configurations, identical seed for each pair), the two tolerance implementations disagree in 24 configurations. This is a comparison under common random draws, not an exact Monte Carlo oracle. 

## Interpretation and limits

The zero-correlation example demonstrates a real numerical issue. A fixed absolute floor in a generic resampling API also introduces a choice of units: moving an otherwise unchanged statistic to sufficiently small magnitudes can cause distinct values to be treated as ties. A correlation-specific treatment or an explicit, scale-aware tolerance deserves consideration; these experiments do not establish a universally correct tolerance or recommend a production change. No full SciPy build, cross-backend test, or full regression suite was performed. This is independent validation of a public proposal, not an upstream submission.

## Reproduce

Save the following as `audit.py` and run with the versions above; it writes individual results to `results.json`. The source expression and the change are taken from the linked public PR, with credit to its author. Automated assistance was used to prepare and run this independent investigation.

```python
"""Independent reproducibility probe for SciPy PR 27239 (not an upstream patch)."""
import inspect, itertools, json, platform, sys
import numpy as np, scipy
from scipy import stats
import scipy.stats._resampling as resampling
import scipy.stats._stats_py as stats_py

OLD = "gamma = xp.abs(eps * observed)"
NEW = "gamma = xp.where(xp.isfinite(observed), xp.maximum(eps, xp.abs(eps * observed)), 0)"

def with_floor(func):
    source = inspect.getsource(func)
    assert source.count(OLD) == 1
    namespace = vars(resampling).copy()
    exec(compile(source.replace(OLD, NEW), "<PR-tolerance-only>", "exec"), namespace)
    return namespace[func.__name__]

floor_perm = with_floor(resampling.permutation_test)
floor_mc = with_floor(resampling.monte_carlo_test)
datasets = [
    ([4,5,6], [0,1,2]),
    ([0,2,7], [1,3,4]),
    ([0,1,6], [2,3,4]),
    ([0,0,1], [0,1,1]),
    ([-7,-2,1], [2,4,8]),
    ([1,2,3], [1,2,3]),
]
exponents = [0,-4,-12,-20,-24,-30,-40,-50,-56,-64,-80]
alternatives = ["less", "greater", "two-sided"]

def exact_p(a,b,alt):
    combined = a+b
    observed = sum(a)-sum(b)
    null = [2*sum(combined[i] for i in group)-sum(combined)
            for group in itertools.combinations(range(len(combined)), len(a))]
    lo = sum(v <= observed for v in null)/len(null)
    hi = sum(v >= observed for v in null)/len(null)
    return {"less":lo,"greater":hi,"two-sided":min(1.,2*min(lo,hi))}[alt]

rows=[]
for i,(a,b) in enumerate(datasets):
    for dtype in (np.float32,np.float64):
        for exponent in exponents:
            scale = dtype(2.**exponent)
            def statistic(x,y,axis):
                return (np.sum(x,axis=axis)-np.sum(y,axis=axis))*scale
            for alt in alternatives:
                ref=exact_p(a,b,alt)
                args=(np.asarray(a,dtype=dtype),np.asarray(b,dtype=dtype))
                base=stats.permutation_test(args,statistic,n_resamples=np.inf,alternative=alt)
                head=floor_perm(args,statistic,n_resamples=np.inf,alternative=alt)
                assert len(base.null_distribution)==20
                assert np.array_equal(base.null_distribution,head.null_distribution)
                rows.append(dict(dataset=i,dtype=dtype.__name__,exponent=exponent,alternative=alt,
                                 oracle=ref,base=float(base.pvalue),floor=float(head.pvalue)))
# Exact-zero Pearson report: all distinct permutations of y, tested in both states.
x=[0,0,0,1,1,1]
y=[0,0,2,0,1,1]
pearson=[]
for yp in sorted(set(itertools.permutations(y))):
    if sum(yp[:3]) != sum(yp[3:]): continue
    method=stats.PermutationMethod(n_resamples=np.inf)
    base=stats.pearsonr(x,yp,method=method)
    orig=stats_py.permutation_test
    try:
        stats_py.permutation_test=floor_perm
        head=stats.pearsonr(x,yp,method=method)
    finally:
        stats_py.permutation_test=orig
    pearson.append(dict(y=yp,r=float(base.statistic),base=float(base.pvalue),floor=float(head.pvalue)))
# Monte Carlo comparison: seeded normal draws and identical statistic except scale.
mc=[]
for dtype in (np.float32,np.float64):
    for exp in exponents:
        for alt in alternatives:
            def run(fn):
                rng=np.random.default_rng(42)
                def rvs(size): return rng.standard_normal(size).astype(dtype)
                def statistic(x,axis): return np.sum(x,axis=axis)*dtype(2.**exp)
                return fn(np.asarray([1,2,3,4],dtype=dtype),rvs,statistic,
                          n_resamples=999,alternative=alt).pvalue
            mc.append(dict(dtype=dtype.__name__,exponent=exp,alternative=alt,
                           base=float(run(stats.monte_carlo_test)),floor=float(run(floor_mc))))
def same(a,b): return abs(a-b)<1e-7
print("versions",sys.version.split()[0],np.__version__,scipy.__version__,platform.machine())
print("permutation",len(rows),sum(same(r["base"],r["oracle"]) for r in rows),sum(same(r["floor"],r["oracle"]) for r in rows))
for dt in ("float32","float64"):
    rr=[r for r in rows if r["dtype"]==dt]
    print(dt,len(rr),sum(same(r["floor"],r["oracle"]) for r in rr))
    print([(e,sum(not same(r["floor"],r["oracle"]) for r in rr if r["exponent"]==e)) for e in exponents])
print("pearson",len(pearson),sum(same(r["base"],1) for r in pearson),sum(same(r["floor"],1) for r in pearson))
print("mc",len(mc),sum(not same(r["base"],r["floor"]) for r in mc))
print("example",next(r for r in rows if r["dataset"]==0 and r["dtype"]=="float64" and r["exponent"]==-64 and r["alternative"]=="two-sided"))
with open("results.json","w") as f: json.dump({"permutation":rows,"pearson":pearson,"monte_carlo":mc},f,indent=2)

```
