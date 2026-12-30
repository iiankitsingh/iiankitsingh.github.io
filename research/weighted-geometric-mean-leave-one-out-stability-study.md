# Weighted geometric mean: stable leave-one-out evaluation

**Independent numerical-methods study · 30 December 2026**

## Motivation

The open discussion in [sktime/sktime #12382](https://github.com/sktime/sktime/issues/12382) considers mathematically consistent weighted jackknife pseudo-values. Other contributors are already discussing base and specialized implementations; this note only examines a separable numerical issue in the leave-one-out geometric mean component. It is not a patch or an attribution claim for the existing proposals.

For positive errors x_j and nonnegative weights w_j, a leave-one-out geometric mean is exp(sum_{j != i} w_j log(x_j) / sum_{j != i} w_j). Subtracting a dominant contribution from the total can lose most meaningful digits. Moreover, a zero error with zero weight should not introduce a nan in this mathematical definition; a positive-weight zero makes the mean zero. A leave-one-out subset with no remaining positive weight has an undefined geometric mean.

## Method

Generate 420 synthetic cases with n=3,8,31; one selected weight 2^k for k=0,20,40,52,54,60,80; remaining weights selected from 1,2,4; five replications per configuration. Four classes of fixtures include strictly positive errors, zero errors, zero-weight zero errors, and a single positive weight. Nonzero errors are exp(U[-3,3]).

Compare a straightforward vectorized total-minus-held-out log-sum implementation against independently formed prefix/suffix sums (no subtraction of the dominant term). Track positive-weight zero counts separately and explicitly mark zero remaining mass as undefined. Use a 90-digit Decimal direct leave-one-out oracle, based on the exact converted input floats. Every comparison uses rtol=1e-12, atol=1e-14 and matching undefined values. Test scale invariance by multiplying all weights by 1024. Both repeated runs matched byte for byte.

Python 3.12.16, NumPy 2.3.5.

## Findings

- Prefix/suffix method: 5,880/5,880 matches to the direct oracle, including 105 undefined values.
- Subtractive method: 1,663 mismatches across all fixture classes.
- Scale invariance: 5,880/5,880 checks passed for the prefix/suffix method.

On strictly positive error fixtures, the dominant-weight removal breaks the subtraction approach even without zeros.

| Dominant weight | Incorrect dominant removal | Total comparisons | Incorrect overall |
|---:|---:|---:|---:|
| 2^0 | 0/15 | 210 | 0 |
| 2^20 | 13/15 | 210 | 13 |
| 2^40 | 15/15 | 210 | 15 |
| 2^52 | 15/15 | 210 | 15 |
| 2^54 | 15/15 | 210 | 15 |
| 2^60 | 15/15 | 210 | 15 |
| 2^80 | 15/15 | 210 | 15 |

All 15 dominant-removal cases at 2^40 or higher disagreed at the chosen tolerance; at 2^20, 13/15 did. Summing disjoint prefixes and suffixes gave linear-time work without subtractive cancellation of the omitted observation in this bounded input grid. These are leave-one-out means, not full pseudo-value results; very small residual masses may reduce the influence of some differences on the final pseudo-value.

The test intentionally restricts inputs to finite nonnegative weights and finite nonnegative errors, excludes arbitrary extremely large values that may overflow sums/products, and does not resolve the public metric's pseudo-value convention or invalid-input policy. No claim that upstream implements the tested subtractive expression is made. Integration would require maintainer coordination and tests against the actual metric API, including any normalization convention and single-positive-weight policy.

## Reproduction

Save as audit.py and run twice under the versions above.
```python
"""Numerical comparison for weighted geometric leave-one-out means."""
import json, math, sys
from decimal import Decimal, localcontext
from collections import Counter
import numpy as np

def oracle(x,w):
    with localcontext() as ctx:
        ctx.prec=90
        xd=[Decimal(float(v)) for v in x]
        wd=[Decimal(float(v)) for v in w]
        result=[]
        for i in range(len(x)):
            pairs=[(a,b) for j,(a,b) in enumerate(zip(xd,wd)) if j!=i and b>0]
            if not pairs:
                result.append(float("nan"))
            elif any(a==0 for a,b in pairs):
                result.append(0.)
            else:
                result.append(float((sum(b*a.ln() for a,b in pairs)/sum(b for a,b in pairs)).exp()))
        return np.array(result)

def subtractive(x,w):
    with np.errstate(all="ignore"):
        return np.exp((np.sum(w*np.log(x))-w*np.log(x))/(w.sum()-w))

def leave_sum(a):
    p=np.concatenate(([0.],np.cumsum(a[:-1])))
    s=np.concatenate((np.cumsum(a[:0:-1])[::-1],[0.]))
    return p+s

def separate(x,w):
    terms=np.zeros_like(x)
    pos=(x>0)&(w>0)
    terms[pos]=w[pos]*np.log(x[pos])
    leftover=leave_sum(w)
    zeros=leave_sum(((x==0)&(w>0)).astype(float))
    with np.errstate(divide="ignore",invalid="ignore"):
        out=np.exp(leave_sum(terms)/leftover)
    return np.where(leftover==0,np.nan,np.where(zeros>0,0.,out))

rng=np.random.default_rng(20261230)
tally=Counter()
by_exponent={}
for n in (3,8,31):
    for k in (0,20,40,52,54,60,80):
        for scenario in ("positive","zero_error","zero_weight","single_positive_weight"):
            for j in range(5):
                x=np.exp(rng.uniform(-3,3,size=n))
                w=rng.choice([1.,2.,4.],size=n)
                dom=j%n
                w[dom]=float(2**k)
                if scenario=="zero_error": x[(dom+1)%n]=0.
                if scenario=="zero_weight": 
                    x[(dom+1)%n]=0.;w[(dom+1)%n]=0.
                if scenario=="single_positive_weight":w[:]=0.;w[dom]=1.
                truth=oracle(x,w)
                old=subtractive(x,w);new=separate(x,w)
                same=lambda a: np.isclose(a,truth,rtol=1e-12,atol=1e-14,equal_nan=True)
                good_old=same(old);good_new=same(new)
                assert good_new.all(),(x,w,truth,new)
                tally["fixtures"]+=1
                tally["loo_values"]+=n
                tally["reference_matches"]+=int(good_new.sum())
                tally["subtractive_mismatches"]+=int((~good_old).sum())
                tally["undefined_oracle"]+=int(np.isnan(truth).sum())
                if scenario=="positive":
                    bucket=by_exponent.setdefault(k,Counter())
                    bucket["checks"]+=n
                    bucket["subtractive_mismatches"]+=int((~good_old).sum())
                    if not good_old[dom]:bucket["dominant_removal_mismatches"]+=1
                    bucket["dominant_removal_checks"]+=1
                # Scaling by a positive power of two must not alter the answer.
                scaled=separate(x, w*2.**10)
                assert np.allclose(new,scaled,rtol=1e-12,atol=1e-14,equal_nan=True)
                tally["scale_checks"]+=n
print(json.dumps({"python":sys.version.split()[0],"numpy":np.__version__,**tally,
                  "positive_error_by_weight_exponent":by_exponent},indent=2,sort_keys=True))

```

## Replay result

```json
{
  "fixtures": 420,
  "loo_values": 5880,
  "numpy": "2.3.5",
  "positive_error_by_weight_exponent": {
    "0": {
      "checks": 210,
      "dominant_removal_checks": 15,
      "subtractive_mismatches": 0
    },
    "20": {
      "checks": 210,
      "dominant_removal_checks": 15,
      "dominant_removal_mismatches": 13,
      "subtractive_mismatches": 13
    },
    "40": {
      "checks": 210,
      "dominant_removal_checks": 15,
      "dominant_removal_mismatches": 15,
      "subtractive_mismatches": 15
    },
    "52": {
      "checks": 210,
      "dominant_removal_checks": 15,
      "dominant_removal_mismatches": 15,
      "subtractive_mismatches": 15
    },
    "54": {
      "checks": 210,
      "dominant_removal_checks": 15,
      "dominant_removal_mismatches": 15,
      "subtractive_mismatches": 15
    },
    "60": {
      "checks": 210,
      "dominant_removal_checks": 15,
      "dominant_removal_mismatches": 15,
      "subtractive_mismatches": 15
    },
    "80": {
      "checks": 210,
      "dominant_removal_checks": 15,
      "dominant_removal_mismatches": 15,
      "subtractive_mismatches": 15
    }
  },
  "python": "3.12.16",
  "reference_matches": 5880,
  "scale_checks": 5880,
  "subtractive_mismatches": 1663,
  "undefined_oracle": 105
}
```
