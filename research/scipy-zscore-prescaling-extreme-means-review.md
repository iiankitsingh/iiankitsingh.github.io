# SciPy standard scores: numerical review of prescaling and extreme means

**Independent source-pinned review, December 31, 2026.** Related to the existing [SciPy issue #27490](https://github.com/scipy/scipy/issues/27490) and [PR #27496](https://github.com/scipy/scipy/pull/27496) by Linchen-Xu. The upstream PR was open when inspected. No upstream submission, endorsement, merge, or co-authorship is claimed.

## Scope

The existing PR prescales the demeaned reference array to prevent variance overflow/underflow. This approach fixes many important cases. It still computes the mean and subtraction in the original scale, though, so that arithmetic can overflow when finite values approach the dtype maximum. The narrow local proof of concept explores scaling the reference and score arrays by a common power of two **before** computing their mean or performing subtraction.

## Environment and oracle

Python 3.12.16, NumPy 2.3.5 and released SciPy 1.17.0, cloud CPU. Compared the actual released `scipy.stats.zmap` with the extracted numerical `zmap` functions from upstream main [f0f982a](https://github.com/scipy/scipy/commit/f0f982afa1acf5b77334ca63a2808adae334c2d6) and existing PR head [1aadaf6](https://github.com/scipy/scipy/pull/27496/commits/1aadaf6e150726b3319f1e094045edd6113066b6). This is **not a complete build of either source revision**: the two function bodies are executed against the installed SciPy 1.17.0 helper functions, with the newer capability decorator removed and `masked_ok` keyword discarded for ordinary ndarray-only testing. Numerical bodies were unchanged. A complete upstream checkout and CI run are still necessary.

The independent reference directly converts the stored float32/float64 operands to decimal and recomputes the mean, squared deviations, sample variance and scores with 100-digit decimal precision. It does not use NumPy's variance or the candidate's scaled calculation. The tests use nonconstant 1D NumPy arrays with powers-of-two scaling, ddof 0 and 1, both identity scores (the zscore path in zmap) and out-of-sample scores, selected NaN-omit controls, and finite extremal dtype values. Matching tolerance is 3e-5 for float32 and 1e-11 for float64 (absolute and relative). No full masked-array, complex, multi-axis, lazy backend, or array API conformance claim is made.

## Results

2940 input cases, 11760 method evaluations, 13200 shape/input assertions per execution. Two execution outputs matched byte-for-byte.

| Regime | Cases | SciPy 1.17 matches | Main matches | PR matches | Scale-before-mean proof of concept matches |
|---|---:|---:|---:|---:|---:|
| float32/extreme | 12 | 0 | 0 | 4 | 12 |
| float32/large | 486 | 0 | 0 | 486 | 486 |
| float32/ordinary | 486 | 486 | 486 | 486 | 486 |
| float32/small | 486 | 0 | 0 | 486 | 486 |
| float64/extreme | 12 | 0 | 0 | 4 | 12 |
| float64/large | 486 | 0 | 0 | 352 | 486 |
| float64/ordinary | 486 | 486 | 486 | 486 | 486 |
| float64/small | 486 | 0 | 0 | 484 | 486 |
| Total | 2940 | 972 | 972 | 2788 | 2940 |

The proposed change matched 2788/2940, fixing many failures in the release and main numerical paths. The remaining 152 mismatches in the pinned, mixed-version test harness are informative, not proof of production behavior or regression. The local scale-before-mean alternative matched the full grid, including all extremal controls. For float32, `[max, 0.75*max, 0.5*max]` returned NaNs in the pinned PR harness whereas the reference is approximately [1.22474490, -4.87e-8, -1.22474485] with ddof=0. The first reduction overflows before the proposed post-centering scaling. Finite float64 arrays of opposite signs near maximum magnitude can also overflow upon mean/subtraction. Scaling into a safe power-of-two range before those operations avoids these particular failures.

## Limits and potential follow-up

The proof of concept is **not a replacement for SciPy zmap**. It lacks constant/nearly-constant policy, masked arrays, complex values, nonfinite input handling, arbitrary axes and device backends. A score with a scale much larger than its tiny reference array may itself overflow during scaling; this different-scale case is not tested here. Rounding near constant values must preserve SciPy semantics. The proper next step is discussion with the PR author and a personally reviewed patch, full-source build and tests before any upstream submission. See [SciPy contribution policy](https://docs.scipy.org/doc/scipy/dev/conduct/ai_policy.html).

## Replay

Retrieve the two exact source files with Git using the public repository, preserving the stated commit IDs, and save them as /tmp/zscore-main.py and /tmp/zscore-pr.py. Use NumPy 2.3.5 and SciPy 1.17.0. The following replay prints detailed case totals and residual examples. Run twice and compare JSON.

```python
import ast, json, warnings, sys, math
from decimal import Decimal, localcontext
from collections import defaultdict
import numpy as np
import scipy
from scipy import stats
import scipy.stats._stats_py as mod

def extract(path):
    tree=ast.parse(open(path).read())
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="zmap")
    fn.decorator_list=[]  # Capability metadata; numerical body unchanged.
    env=vars(mod).copy()
    # Released SciPy 1.17's helper has no masked_ok keyword.
    # Only ordinary NumPy ndarrays are tested, so omit that compatibility flag.
    env["array_namespace"]=lambda *args,masked_ok=False:mod.array_namespace(*args)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),path,"exec"),env)
    return env["zmap"]
baseline=extract("/tmp/zscore-main.py")
candidate=extract("/tmp/zscore-pr.py")
def experimental(scores,compare,axis=0,ddof=0,nan_policy="propagate"):
    # Narrow proof of concept only: real 1D arrays, nonconstant finite observations.
    magnitude=float(np.nanmax(np.abs(compare)))
    _, exponent=math.frexp(magnitude)
    # Scale before reduction and subtraction, not just before squaring.
    v=np.ldexp(compare,-exponent)
    a=np.ldexp(scores,-exponent)
    mean=np.nanmean(v) if nan_policy=="omit" else np.mean(v)
    sd=np.nanstd(v,ddof=ddof) if nan_policy=="omit" else np.std(v,ddof=ddof)
    return (a-mean)/sd
funcs={"release":stats.zmap,"main":baseline,"pr":candidate,"experimental":experimental}
def oracle(scores,compare,ddof,nan_policy="propagate"):
    with localcontext() as ctx:
        ctx.prec=100
        obs=[Decimal.from_float(float(x)) for x in compare if not np.isnan(x)]
        mean=sum(obs)/len(obs)
        sd=(sum((x-mean)**2 for x in obs)/(len(obs)-ddof)).sqrt()
        return np.array([float((Decimal.from_float(float(x))-mean)/sd) if not np.isnan(x) else np.nan for x in scores])
def run():
    rng=np.random.default_rng(812701)
    outcomes=defaultdict(lambda:defaultdict(int))
    examples=[]
    checks=0
    def check(x):
        nonlocal checks
        checks+=1; assert x
    def test(scores,compare,ddof,regime,nan_policy="propagate"):
        ref=oracle(scores,compare,ddof,nan_policy)
        dtype=scores.dtype
        rtol=3e-5 if dtype==np.float32 else 1e-11
        for name,f in funcs.items():
            stat=outcomes[regime]; stat[name+"_n"]+=1
            with warnings.catch_warnings(),np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                try: out=np.asarray(f(scores,compare,ddof=ddof,nan_policy=nan_policy))
                except Exception as exc:
                    stat[name+"_raises"]+=1
                    if len(examples)<12: examples.append({"method":name,"regime":regime,"error":type(exc).__name__})
                    continue
            match=out.shape==ref.shape and np.allclose(out,ref,rtol=rtol,atol=rtol,equal_nan=True)
            stat[name+"_matched"]+=int(match)
            stat[name+"_nonfinite_mismatch"]+=int(np.any(np.isfinite(ref)&~np.isfinite(out)))
            if name=="pr" and not match and len(examples)<12:
                examples.append({"method":name,"regime":regime,"dtype":str(dtype),"ddof":ddof,
                                 "scores":[str(x) for x in scores],"compare":[str(x) for x in compare],
                                 "actual":[str(x) for x in out],"reference":[str(x) for x in ref]})
            check(out.shape==ref.shape)
    for dtype,exps in [(np.float32,[-120,-100,-80,-40,0,40,80,100,120]),
                       (np.float64,[-1065,-1000,-700,-350,0,350,700,1000,1020])]:
        for n in (4,8,16,32):
            for rep in range(10):
                unit=rng.integers(-15,16,n)
                if np.ptp(unit)==0:unit[0]+=1
                for e in exps:
                    v=np.ldexp(unit.astype(dtype),e).astype(dtype)
                    check(np.all(np.isfinite(v)))
                    check(np.ptp(unit)>0)
                    extra=np.ldexp(np.array([-7,0,9],dtype=dtype),e).astype(dtype)
                    for ddof in (0,1):
                        group=f"{dtype.__name__}/{'small' if e<(-60 if dtype==np.float32 else -500) else 'large' if e>(60 if dtype==np.float32 else 500) else 'ordinary'}"
                        test(v,v,ddof,group+"/zscore")
                        test(extra,v,ddof,group+"/zmap")
                        if rep==0 and n==8:
                            missing=v.copy();missing[2]=np.nan
                            test(missing,missing,ddof,group+"/omit",nan_policy="omit")
        mx=np.finfo(dtype).max
        extreme=[np.array([mx,-mx],dtype=dtype),np.array([mx,.75*mx,.5*mx],dtype=dtype),
                 np.array([mx,-mx,-mx],dtype=dtype),np.array([-mx,-.75*mx,-.5*mx],dtype=dtype),
                 np.array([mx,-mx,0],dtype=dtype),np.array([mx,.25*mx,-.5*mx,-mx],dtype=dtype)]
        for v in extreme:
            for ddof in (0,1):
                test(v,v,ddof,f"{dtype.__name__}/extreme")
    return {"python":sys.version.split()[0],"numpy":np.__version__,"scipy":scipy.__version__,
            "checks":checks,"outcomes":{k:dict(v) for k,v in outcomes.items()},"examples":examples}
if __name__=="__main__": print(json.dumps(run(),sort_keys=True,indent=2))

```
