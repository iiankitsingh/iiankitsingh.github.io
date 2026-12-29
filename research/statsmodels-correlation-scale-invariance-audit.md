# Statsmodels autocorrelation and cross-correlation scale-invariance audit

December 30, 2026 (IST). Independent numerical investigation prompted by [statsmodels issue #12678](https://github.com/statsmodels/statsmodels/issues/12678), opened by [Linchen-Xu](https://github.com/Linchen-Xu). At the time of the check the issue contains the title and a description heading but no fixture details. The following is an independent test matrix of the reported numerical symptom; no upstream fix or original discovery is claimed.

## Mathematical reference

Autocorrelation and cross-correlation normalized by the series' standard deviations are invariant to independently multiplying each nonconstant input by a positive scalar. For centered arrays a and b of length n, the lag-k cross-correlation is the dot product of a[k:] and b[:n−k], divided by n (or n−k for adjusted estimation) and by the product of the two population standard deviations. For autocorrelation take b=a. On synthetic small integer sequences, this formula is computed directly at moderate scale to avoid overflow/underflow and compared with the actual API after exact power-of-two scaling of the inputs.

## Method

Three deterministic series pairs of lengths 8, 12 and 17, eight scale choices for ACF and twelve pairs of independent positive scales for CCF, adjusted/unadjusted estimation and FFT/direct methods yield 240 configurations with six lags each (1,440 numerical comparisons). Dyadic exponents range from -700 to 800 across the two functions and all scaled input values remain finite. Absolute tolerance is 1e-12. A diagnostic independently normalizes each scaled array by its maximum absolute value before calling the same public API; this is not a code patch.

Environment: statsmodels 0.15.0, NumPy 2.3.5, SciPy 1.17.0, Python 3.12.16, Linux x86-64. Two runs produced byte-identical aggregate JSON. Warnings were recorded rather than discarded from the result.

## Results

| Method | Configurations | Values | Existing API matches | Nonfinite | Diagnostic matches |
|---|---:|---:|---:|---:|---:|
| ACF | 96 | 576 | 360 | 216 | 576 |
| CCF | 144 | 864 | 288 | 288 | 864 |
| **Total** | **240** | **1,440** | **648** | **504** | **1,440** |

Of 792 discrepancies, 504 are nonfinite and 288 are finite but incorrect at the stated tolerance. The number of correct configurations is 108/240. Both FFT and direct methods match 324/720 values each. All 144 moderate, unscaled lag controls match before and after normalization. The existing calls and diagnostic together emitted 210 recorded warnings. In the eight-element ACF example scaled by 2^600, all six estimates are nonfinite, although the reference begins at 1 and is finite throughout. Pre-normalization restores all six.

The experiment checks scale invariance on bounded synthetic examples, not a root-cause analysis of every implementation path or a patch validation. No missing values, constant arrays, confidence intervals, hypothesis tests, extreme dynamic range within a single input, or development source were tested. The diagnostic is appropriate for the tested positive uniform scaling case and is not a general guarantee for finite-precision time-series computation.

## Reproduce

Run `python audit.py` twice in an isolated Python environment with the listed versions. All input sequences are synthetic.

```python
import json, platform, warnings
import numpy as np
import scipy, statsmodels
from statsmodels.tsa.stattools import acf, ccf
fixtures=[
    ([1,4,-2,7,3,-4,2,5],[5,-2,2,3,1,4,-3,7]),
    ([2,5,1,6,-3,7,0,9,3,-2,4,8],[1,0,4,3,8,-3,2,1,7,4,-5,6]),
    ([3,-2,4,7,1,6,-4,0,9,1,2,-3,8,4,2,-1,5],[2,8,-3,6,-1,0,5,3,1,7,-2,4,6,3,-4,2,1]),
]
powers=[-600,-500,-300,0,300,500,600,800]
pair_powers=[(-600,-600),(-500,-500),(-300,700),(700,-300),(0,0),(300,300),
             (500,500),(600,600),(700,-700),(-700,700),(700,0),(0,700)]
def oracle(x,y,adjusted):
    n=len(x)
    a=x-x.mean();b=y-y.mean()
    denom=np.sqrt(np.mean(a*a)*np.mean(b*b))
    return np.array([np.dot(a[k:],b[:n-k])/(n-k if adjusted else n)/denom
                     for k in range(6)])
def normalize(x):
    return x/np.max(np.abs(x))
rows=[]
for fi,(x,y) in enumerate(fixtures):
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    for adjusted in [False,True]:
        for fft in [False,True]:
            for mode,scales in [("acf",[(p,p) for p in powers]),("ccf",pair_powers)]:
                expected=oracle(x,x if mode=="acf" else y,adjusted)
                for px,py in scales:
                    a=np.ldexp(x,px);b=np.ldexp(y,py)
                    with warnings.catch_warnings(record=True) as ws:
                        warnings.simplefilter("always")
                        if mode=="acf":
                            obs=acf(a,adjusted=adjusted,fft=fft,nlags=5)
                            diag=acf(normalize(a),adjusted=adjusted,fft=fft,nlags=5)
                        else:
                            obs=ccf(a,b,adjusted=adjusted,fft=fft,nlags=6)
                            diag=ccf(normalize(a),normalize(b),adjusted=adjusted,fft=fft,nlags=6)
                    match=np.isclose(obs,expected,rtol=0,atol=1e-12)
                    dm=np.isclose(diag,expected,rtol=0,atol=1e-12)
                    rows.append(dict(fixture=fi,mode=mode,adjusted=adjusted,fft=fft,px=px,py=py,
                        passing=int(match.sum()),diagnostic=int(dm.sum()),nonfinite=int((~np.isfinite(obs)).sum()),
                        warnings=len(ws),observed=[float(v) if np.isfinite(v) else None for v in obs],
                        expected=expected.tolist(),normal=diag.tolist()))
def summary(rs):
    return dict(configs=len(rs),values=6*len(rs),passing=sum(r["passing"] for r in rs),
                diagnostic=sum(r["diagnostic"] for r in rs),nonfinite=sum(r["nonfinite"] for r in rs),
                whole_series_correct=sum(r["passing"]==6 for r in rs),warnings=sum(r["warnings"] for r in rs))
result=dict(python=platform.python_version(),arch=platform.machine(),numpy=np.__version__,
            scipy=scipy.__version__,statsmodels=statsmodels.__version__,
            total=summary(rows),by_mode={m:summary([r for r in rows if r["mode"]==m]) for m in ["acf","ccf"]},
            by_fft={str(f):summary([r for r in rows if r["fft"]==f]) for f in [False,True]},
            neutral=summary([r for r in rows if r["px"]==r["py"]==0]),
            example=next(r for r in rows if r["mode"]=="acf" and r["fixture"]==0 and r["px"]==600 and not r["adjusted"] and r["fft"]))
print(json.dumps(result,indent=2,sort_keys=True))

```
