# Exact interval probabilities for affine-transformed Uniform distributions

**Independent numerical validation, 30 December 2026.** Not a submitted or merged upstream pull request.

## Research question

[Issue #27391](https://github.com/scipy/scipy/issues/27391), reported by atomicdjt, describes incorrect two-bound Uniform CDF values when a location is much larger than a scale. [PR #27395](https://github.com/scipy/scipy/pull/27395), by susmita9878, investigates transforming bounds before clipping. This audit tests the underlying mathematical property across both signs of the affine scale and both interval orderings, using an independent exact rational oracle. It does not test or endorse the complete PR.

## Method

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Linux x86-64 CPU. Each input binary64 value is converted exactly to a Fraction. The reference probability is the overlap of the ordered physical interval and the exact support divided by support width, with a negative sign for reversed bounds (the two-bound CDF's signed convention). Five locations, seven positive scale-to-ULP ratios, two scale signs, and 49 ordered coordinate pairs give 3,430 cases. At location zero a 0.125 reference step is used for a well-scaled control. All probability comparisons use absolute tolerance 1e-13 and relative tolerance 1e-11.

The diagnostic uses the public base Uniform CDF on the original query endpoints after mapping them back to standardized coordinates; for negative scale the bounds are reversed. This is a separate diagnostic path, not a patched upstream implementation.

## Results

| Cases | Existing SciPy 1.17.0 correct | Standard-coordinate diagnostic correct |
|---|---:|---:|
| All | 2,526/3,430 | 3,430/3,430 |
| Forward or equal bounds | 1,496/1,960 | 1,960/1,960 |
| Reversed bounds | 1,030/1,470 | 1,470/1,470 |
| Well-scaled location zero | 686/686 | 686/686 |

904 existing results disagree with the exact mathematical reference, including 264 non-finite results. The diagnostic agrees in all 3,430 cases. Two independent executions returned identical aggregate output.

At location 2^52, bounds [loc−2, loc+2] mathematically contain the complete support for each of the following scales:

| Scale | Exact probability | Existing CDF |
|---:|---:|---:|
| +0.25 / −0.25 | 1 | 0 |
| +0.75 / −0.75 | 1 | NaN |
| +1.25 / −1.25 | 1 | 0.8 |

This corroborates the public report and extends it to negative scale and reversed intervals. The relevant [release validator](https://github.com/scipy/scipy/blob/v1.18.1/scipy/stats/_distribution_infrastructure.py#L1106-L1154) clips physical endpoints before the [affine wrapper](https://github.com/scipy/scipy/blob/v1.18.1/scipy/stats/_distribution_infrastructure.py#L4326-L4338) transforms them. The experiments use an older installed wheel, not a native build of that release or the proposed PR head. The results apply only to finite binary64 dyadic parameters in this grid; no conclusions about arbitrary real distributions, extreme underflow/overflow, zero scales, log-probability, or other backends are made.

## Reproduction

Save as `audit.py` and execute with the versions above. The original issue and proposed direction are credited to the authors linked above. Automated assistance was used for the independent experimental design, execution and note.

```python
"""Affine Uniform interval probability audit, independent of upstream patch."""
from fractions import Fraction
import itertools, math, platform, warnings
import numpy as np
import scipy
from scipy import stats

locations=[0., float(2**40), -float(2**40), float(2**52), -float(2**52)]
ratios=[.125,.25,.5,.75,1.25,2.,8.]
base=stats.Uniform(a=0.,b=1.)
def F(x): return Fraction.from_float(float(x))
def oracle(loc,s,x,y):
    left,right=sorted([F(loc), F(loc)+F(s)])
    a,b=sorted([F(x),F(y)])
    p=max(F(0.), min(b,right)-max(a,left))/(right-left)
    return float(p) * (-1 if x>y else 1)
def near(x,y):
    return bool(np.isfinite(x) and math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-13))
rows=[]
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for loc in locations:
        step=math.ulp(abs(loc)) if loc else .125
        # Binary64 inputs are represented exactly by Fraction, including asymmetric spacing near powers of two.
        offsets=[-4,-2,-1,0,1,2,4]
        bounds=sorted(set(float(loc+i*step) for i in offsets))
        points=list(itertools.product(bounds,repeat=2))
        x,y=np.asarray(points).T
        for ratio,sign in itertools.product(ratios,[-1,1]):
            s=step*ratio*sign
            rv=base*s+loc
            actual=rv.cdf(x,y)
            # Diagnostic alternative: transform the original query coordinates, not clipped physical endpoints.
            tx,ty=(x-loc)/s,(y-loc)/s
            if s<0: tx,ty=ty,tx
            controlled=base.cdf(tx,ty)
            for a,b,v,c in zip(x,y,actual,controlled):
                p=oracle(loc,s,a,b)
                rows.append(dict(loc=loc,scale=s,order='forward' if a<=b else 'reversed',
                                 expected=p,actual=float(np.real(v)),diagnostic=float(np.real(c))))
print('versions',platform.python_version(),np.__version__,scipy.__version__,platform.machine())
for loc in locations:
    rr=[r for r in rows if r["loc"]==loc]
    print(loc,len(rr),sum(near(r["actual"],r["expected"]) for r in rr),sum(near(r["diagnostic"],r["expected"]) for r in rr))
print("total",len(rows),sum(near(r["actual"],r["expected"]) for r in rows),sum(near(r["diagnostic"],r["expected"]) for r in rows))
for order in ['forward','reversed']:
    rr=[r for r in rows if r['order']==order]
    print(order,len(rr),sum(near(r["actual"],r["expected"]) for r in rr),sum(near(r["diagnostic"],r["expected"]) for r in rr))
print("nonfinite baseline",sum(not np.isfinite(r["actual"]) for r in rows))
for s in [.25,.75,1.25,-.25,-.75,-1.25]:
    x=float(2**52)-2;y=float(2**52)+2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        print("full support",s,oracle(float(2**52),s,x,y),base.__class__.__name__,(base*s+float(2**52)).cdf(x,y))

```
