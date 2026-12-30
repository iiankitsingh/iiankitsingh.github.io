# OLS confidence-interval coverage under heteroskedasticity and leverage

**Scope:** Independent numerical research using NumPy 2.3.5, SciPy 1.17.0, Python 3.12.16. Statsmodels was not installed or executed. Its documented covariance estimator definitions were independently implemented; this is not a Statsmodels software audit, upstream PR or defect report.

## Design

Fixed-design Gaussian model y[i] = 1 + 0.5*x[i] + epsilon[i]. Sample sizes 20, 50, 200. Grid x from -2 to 2 or same with last point replaced by 8 (high leverage). Error standard deviations constant 1, sqrt(1+x^2), or 3 when x>1 and 1 elsewhere. 10,000 seeded replications per configuration. Conventional and HC0–HC3 intervals use identical coefficients and Student-t critical values with n-2 df; known-variance oracle uses normal critical value.

Let A=(X'X)^-1, residual e[i], leverage h[i]. Sandwich covariance A X' diag(w) X A; HC0 w=e^2, HC1 w=n*e^2/(n-2), HC2 w=e^2/(1-h), HC3 w=e^2/(1-h)^2. Conventional covariance A*sum(e^2)/(n-2). Oracle uses true conditional error variances.

## Coverage of nominal 95% intervals

| Design | Error pattern | n | Conventional | HC0 | HC1 | HC2 | HC3 | Oracle |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Grid | Constant | 20 | 94.84 | 91.79 | 93.22 | 93.62 | 95.14 | 94.83 |
| Grid | Constant | 50 | 94.86 | 93.88 | 94.33 | 94.45 | 95.04 | 94.64 |
| Grid | Constant | 200 | 94.97 | 94.72 | 94.84 | 94.88 | 95.08 | 94.72 |
| Grid | Quadratic | 20 | 88.97 | 90.65 | 91.97 | 92.61 | 94.30 | 94.80 |
| Grid | Quadratic | 50 | 89.64 | 93.48 | 93.92 | 94.18 | 94.83 | 95.03 |
| Grid | Quadratic | 200 | 89.98 | 94.91 | 95.03 | 95.06 | 95.25 | 95.04 |
| Grid | Right tail | 20 | 89.01 | 90.67 | 92.12 | 92.65 | 94.42 | 95.11 |
| Grid | Right tail | 50 | 88.97 | 93.19 | 93.75 | 94.00 | 94.75 | 94.97 |
| Grid | Right tail | 200 | 88.54 | 94.20 | 94.32 | 94.41 | 94.55 | 94.91 |
| Leverage | Constant | 20 | 95.02 | 80.70 | 82.73 | 87.95 | 93.56 | 95.15 |
| Leverage | Constant | 50 | 95.14 | 88.53 | 89.28 | 91.02 | 93.44 | 95.03 |
| Leverage | Constant | 200 | 95.03 | 93.62 | 93.75 | 94.10 | 94.46 | 95.03 |
| Leverage | Quadratic | 20 | 37.69 | 38.16 | 40.70 | 69.35 | 88.67 | 94.79 |
| Leverage | Quadratic | 50 | 43.04 | 69.67 | 71.25 | 85.21 | 91.79 | 95.13 |
| Leverage | Quadratic | 200 | 57.85 | 92.63 | 92.85 | 94.14 | 95.35 | 95.39 |
| Leverage | Right tail | 20 | 78.87 | 66.38 | 68.55 | 79.17 | 88.76 | 95.23 |
| Leverage | Right tail | 50 | 82.89 | 82.23 | 82.99 | 86.77 | 90.58 | 95.27 |
| Leverage | Right tail | 200 | 85.55 | 92.23 | 92.39 | 92.99 | 93.57 | 95.01 |

High-leverage quadratic n=20: conventional 37.69% (95% Wilson Monte Carlo interval 36.75–38.64%), HC3 88.67% (88.03–89.28%), oracle 94.79% (94.34–95.21%). Paired HC3 improvement 50.98 percentage points (MC SE 0.52 points), still below nominal 95%. Mean widths 0.790053, 2.648975 and 2.810451 respectively. Homoskedastic high-leverage n=20 conventional 95.02% and HC3 93.56%; robust inference is not universally better.

Each pass: 180,000 simulated regressions and 1,080,000 intervals; 630 checks against independent least squares and dense covariance formulas passed. Two complete runs were byte-identical.

## Limits

Robust standard errors can improve coverage under heteroskedasticity, but high leverage and small samples can still cause undercoverage. Fixed designs, independent Gaussian errors, one slope, predefined variance patterns; no real data, model misspecification, random design, dependence or clustering. Critical values held fixed across estimated covariance methods; software defaults may differ. Statsmodels implementation not tested.

Primary references: [OLSResults](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.html), [HC3 standard errors](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.HC3_se.html).

## Reproduce

Save as audit.py; run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit.py. No network or external data.

```python
import numpy as np
import scipy
from scipy.stats import t, norm
import platform
from math import sqrt

R=10000
SEED=20261230
NS=(20,50,200)
DESIGNS=("grid","leverage")
ERRORS=("constant","quadratic","right_tail")
METHODS=("nonrobust","HC0","HC1","HC2","HC3","oracle")
BETA=np.array([1., 0.5])

def wilson(k,n):
    z=norm.ppf(.975)
    p=k/n
    d=1+z*z/n
    c=(p+z*z/(2*n))/d
    h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h

def run():
    print("python",platform.python_version(),"numpy",np.__version__,"scipy",scipy.__version__)
    print("seed",SEED,"trials/config",R,"confidence",.95)
    print("design,error,n,max_h,method,cover,ci_lo,ci_hi,mean_width")
    checks=0
    for d,design in enumerate(DESIGNS):
        for e,error in enumerate(ERRORS):
            for n in NS:
                x=np.linspace(-2.,2.,n)
                if design=="leverage":
                    x[-1]=8.
                X=np.column_stack([np.ones(n),x])
                p=X.shape[1]
                if error=="constant":
                    sigma=np.ones(n)
                elif error=="quadratic":
                    sigma=np.sqrt(1+x*x)
                else:
                    sigma=np.where(x>1.,3.,1.)
                A=np.linalg.inv(X.T@X)
                W=X@A
                h=np.einsum("ij,ij->i",W,X)
                rng=np.random.default_rng(np.random.SeedSequence([SEED,d,e,n]))
                y=X@BETA + rng.standard_normal((R,n))*sigma
                beta_hat=y@W
                resid=y-beta_hat@X.T
                ss=resid**2
                slope_w2=W[:,1]**2
                v=np.column_stack([
                    ss.sum(axis=1)/(n-p)*A[1,1],
                    ss@slope_w2,
                    n/(n-p)*(ss@slope_w2),
                    ss@(slope_w2/(1-h)),
                    ss@(slope_w2/(1-h)**2),
                    np.full(R,np.sum(sigma**2*slope_w2))
                ])
                assert np.isfinite(v).all() and (v>0).all()
                for j in range(5):
                    bh=np.linalg.lstsq(X,y[j],rcond=None)[0]
                    np.testing.assert_allclose(beta_hat[j],bh,atol=1e-12,rtol=1e-12)
                    ej=y[j]-X@bh
                    forms=[A*np.dot(ej,ej)/(n-p)]
                    for scale in (ej**2,n/(n-p)*ej**2,ej**2/(1-h),ej**2/(1-h)**2,sigma**2):
                        forms.append(A@X.T@np.diag(scale)@X@A)
                    np.testing.assert_allclose(v[j],[m[1,1] for m in forms],atol=1e-12,rtol=1e-12)
                    checks+=7
                crit=np.array([t.ppf(.975,n-p)]*5+[norm.ppf(.975)])
                width=2*crit*np.sqrt(v)
                covered=np.abs(beta_hat[:,1,None]-BETA[1])<=width/2
                for i,method in enumerate(METHODS):
                    k=int(covered[:,i].sum())
                    lo,hi=wilson(k,R)
                    print(f"{design},{error},{n},{h.max():.4f},{method},{k/R:.4f},{lo:.4f},{hi:.4f},{width[:,i].mean():.6f}")
                delta=covered[:,4].astype(int)-covered[:,0].astype(int)
                print(f"paired HC3-minus-nonrobust {design}/{error}/{n}: {delta.mean():+.4f} (MC SE {delta.std(ddof=1)/sqrt(R):.4f})")
    print("independent formula checks",checks)

if __name__=="__main__":
    run()
```
