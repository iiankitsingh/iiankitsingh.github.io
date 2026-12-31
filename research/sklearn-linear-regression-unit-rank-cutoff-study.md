# LinearRegression dense rank cutoff, feature units and near collinearity

**Independent reproducibility study, 31 December 2026.** This is not an upstream PR, review submission or merge. [Issue #35891](https://github.com/scikit-learn/scikit-learn/issues/35891) is marked Needs Triage and explicitly not ready for a PR; no submission was made. Original issue credit: brycewang-stanford. The prior [merged change #33565](https://github.com/scikit-learn/scikit-learn/pull/33565) exposed the dense least-squares cutoff through `tol`.

## Question

Can the dense solver remove a relevant independent feature merely because its measurement units differ, and does re-solving on unit-normalized columns also preserve the intended treatment of near-collinearity?

## Methods

Actual released scikit-learn **1.8.0 and 1.9.1**, each with NumPy 2.3.5, SciPy 1.17.0, Python 3.12.16. Inspection of the installed dense fit confirms that 1.8.0 calculates the cutoff from shape and machine epsilon, whereas 1.9.1 passes the estimator's tolerance directly to SciPy's least-squares solver. No source patch or monkeypatch was used.

40 seeded datasets, 400 training and 200 clean test observations each. Two predictors; the first is standard normal and the second is either independent standard normal (delta=1), or first predictor + delta times an independent standard normal (delta 0.01, 0.0001, 1e-6, 1e-8, 0). True conditional mean is 2 + first predictor + 0.5 times second predictor; training errors have standard deviation 0.5. The seven positive unit factors for the first feature range 1–1e12. Repeat with and without fixed positive sample weights. **3,360 fixtures per release**.

Compare four output policies: raw `tol=1e-6`; raw `tol=1e-15`; center and unit-L2-normalize columns using training observations and weights, then fit at default tolerance; conditional policy selecting the normalized fit only when the raw fit reports rank less than two and the normalized fit has rank two. Conditional policy reuses previously fitted model results, not a separately timed solver. The canonical comparison is the model normalized in the original units with the same release. Independent NumPy SVD verifies the raw and normalized rank using each release's observed threshold.

## Results

Across both releases, 26,880 method evaluations (13,440 each, including derived conditional results), 13,440 independent SVD rank checks all agreeing, 6,720 normalized rank invariance checks, 6,720 normalized prediction checks within absolute 1e-6, and 5,429,760 finite coefficient/prediction output values. Each release was run twice with identical output.

**Independent columns, scale first feature by 1e7**, 80 weighted/unweighted fixtures:

| Release / policy | Full rank | Mean clean test MSE |
|---|---:|---:|
| 1.8.0 raw | 80/80 | 0.00171124 |
| 1.9.1 raw default | 0/80 | 0.25032330 |
| 1.9.1 small tolerance | 80/80 | 0.00171124 |
| 1.9.1 normalized | 80/80 | 0.00171124 |
| 1.9.1 conditional | 80/80 | 0.00171124 |

At unit factor 1e6, only 31 of 80 independent-column raw fits in 1.9.1 retained both predictors. At 1e7 the raw default's clean prediction MSE was about 146 times its canonical normalized counterpart, and maximum prediction shift was 2.0132. The normalized and conditional independent-column results agreed with canonical predictions within 4e-15 at scale 1e7.

**Near-collinearity, delta 1e-8, no unit imbalance** (80 fixtures, 1.9.1):

| Policy | Full rank | Mean clean test MSE | Median coefficient-error norm |
|---|---:|---:|---:|
| Raw default | 0/80 | 0.00103283 | 0.353707 |
| Small tolerance | 80/80 | 0.00171124 | 2,240,076.5 |
| Normalized default | 0/80 | 0.00103283 | 0.353707 |
| Conditional | 0/80 | 0.00103283 | 0.353707 |

The conditional policy retains default truncation for genuinely nearly collinear normalized columns, avoiding the pathological coefficient amplification of a blanket tiny tolerance. However, it does not make all rank-deficient coefficients invariant: when delta=0 the raw/conditional solutions at 1e7 have median coefficient-error norm 0.707190 versus 0.353707 for normalization, despite essentially identical held-out predictions. Nonidentified coefficients are not uniquely recoverable. Also, at delta=0.01 and unit factor 1e7, default truncation gives clean prediction MSE 0.00105230, compared with 0.00171124 after restoring both directions: preserving a numerical rank is not a universal guarantee of improved statistical risk.

## Interpretation and limits

A rank threshold can unintentionally encode measurement units. Normalization offers a useful diagnostic for full-rank designs; lowering the cutoff indiscriminately can admit noise-sensitive directions. Conditional re-solving demonstrates the tradeoff identified in the issue, but it changes behavior by design and is not a drop-in API recommendation. Synthetic Gaussian predictors, only two dense features, positive weights, default intercept, float64, clean held-out target, no real applications or factorization timing. This does not cover sparse, positive/constrained, multioutput, no-intercept, or float32 paths. The policy decision is for upstream maintainers.

## Reproduce

Run the same script in two fresh environments, each using one of the tested releases. Example:

```sh
python -m venv .venv
.venv/bin/pip install scikit-learn==1.9.1 numpy==2.3.5 scipy==1.17.0
# Save the block as study.py.
.venv/bin/python study.py > current1.txt
.venv/bin/python study.py > current2.txt
diff -u current1.txt current2.txt
# Repeat in a separate environment with scikit-learn==1.8.0.
```

```python
import collections
import math
import numpy as np
import scipy
import sklearn
from sklearn.linear_model import LinearRegression
ratios=[1.,1e3,1e5,1e6,1e7,1e9,1e12]
deltas=[1.,1e-2,1e-4,1e-6,1e-8,0.]
N=400
M=200
tol=1e-6
rng=np.random.default_rng(35891)
beta=np.array([1.0,0.5])
methods=("raw","smalltol","normalized","conditional")
records=collections.defaultdict(list)
counts=collections.Counter()
def fit(x,y,w,t):
    return LinearRegression(tol=t).fit(x,y,sample_weight=w)
def normalized_input(x,w):
    avg=np.average(x,axis=0,weights=w)
    v=x-avg
    norm=np.sqrt(np.sum(v*v if w is None else v*v*w[:,None],axis=0))
    return avg,np.where(norm>0,norm,1)
def svd_rank(x,w,t):
    v=x-np.average(x,axis=0,weights=w)
    if w is not None:v=v*np.sqrt(w[:,None])
    s=np.linalg.svd(v,compute_uv=False)
    return int(np.sum(s>t*s[0]))
for seed in range(40):
    x1,z=rng.normal(size=(2,N+M))
    eps=rng.normal(scale=.5,size=N)
    weights=rng.uniform(.2,2.0,size=N)
    for d in deltas:
        x2=z if d==1 else x1+d*z
        X=np.column_stack((x1,x2))
        clean=2.0+X@beta
        y=clean[:N]+eps
        for weighted,w in [(False,None),(True,weights)]:
            centered,sc=normalized_input(X[:N],w)
            canonical=(X-centered)/sc
            # Canonical experiment defines the normalized rank policy.
            canon=fit(canonical[:N],y,w,tol)
            canonical_pred=canon.predict(canonical[N:])
            for ratio in ratios:
                units=np.array([ratio,1.])
                x=X*units
                avg,norm=normalized_input(x[:N],w)
                xn=(x-avg)/norm
                raw=fit(x[:N],y,w,tol)
                tiny=fit(x[:N],y,w,1e-15)
                normfit=fit(xn[:N],y,w,tol)
                report={
                  "raw":(raw.rank_,raw.predict(x[N:]),raw.coef_*units),
                  "smalltol":(tiny.rank_,tiny.predict(x[N:]),tiny.coef_*units),
                  "normalized":(normfit.rank_,normfit.predict(xn[N:]),normfit.coef_/norm*units)
                }
                report["conditional"]=report["normalized"] if raw.rank_<2 and normfit.rank_==2 else report["raw"]
                # Cross-check raw/normalized rank with separate NumPy SVD.
                oracle_t=tol if sklearn.__version__.startswith("1.9") else max(N,2)*np.finfo(float).eps
                for k,matrix,model in [("raw",x[:N],raw),("normalized",xn[:N],normfit)]:
                    counts["rank_tests"]+=1
                    counts["rank_matches"]+=int(svd_rank(matrix,w,oracle_t)==model.rank_)
                assert np.all(np.isfinite(canonical_pred))
                assert normfit.rank_==canon.rank_
                counts["normalized_rank_invariance"]+=1
                pred_delta=np.max(np.abs(report["normalized"][1]-canonical_pred))
                # Near-collinear fits may amplify floating-point cancellation.
                counts["normalized_pred_close"]+=int(pred_delta<=1e-6)
                counts["normalized_pred_tests"]+=1
                for method,(rank,pred,coef) in report.items():
                    assert np.isfinite(pred).all()
                    assert np.isfinite(coef).all()
                    counts["finite_outputs"]+=len(pred)+len(coef)
                    records[d,ratio,method].append([int(rank==2),np.mean((pred-clean[N:])**2),
                                                 np.max(np.abs(pred-canonical_pred)),
                                                 np.linalg.norm(coef-beta)])
print("versions",sklearn.__version__,np.__version__,scipy.__version__)
print("fixtures",40*len(deltas)*len(ratios)*2,"model evaluations",40*len(deltas)*len(ratios)*2*4)
print("counts",dict(counts))
for d in deltas:
    for ratio in ratios:
        if ratio not in (1.,1e5,1e6,1e7,1e12):continue
        print("delta",d,"scale",ratio)
        for method in methods:
            v=np.array(records[d,ratio,method])
            print(method,"full-rank",int(v[:,0].sum()),"clean_mse",format(v[:,1].mean(),".8g"),"max-shift",format(v[:,2].max(),".8g"),"median-coef-error",format(np.median(v[:,3]),".8g"))
for d in deltas:
    for r in ratios:
        for m in methods:assert len(records[d,r,m])==80
# Strict normalized full-rank check for independent columns only.
assert np.array(records[1.,1e12,"normalized"])[:,0].sum()==80
assert np.array(records[1.,1e12,"normalized"])[:,2].max()<1e-8
```

Sources: the issue, original merged change, [LinearRegression API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html), [SciPy least squares API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html).
