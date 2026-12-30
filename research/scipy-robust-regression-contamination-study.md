# SciPy robust regression under contaminated training observations

**Scope:** Independent synthetic numerical research, not a SciPy defect report or upstream contribution. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

Fit y=2-1.25*x+Gaussian noise, x uniform [-2,2], 100 training and 1024 independent uncontaminated test observations. Compare actual SciPy least_squares squared, Huber, soft_l1 loss across 48 seeds, nine contamination conditions (clean and 5%/20% responses contaminated by 8/20 noise SD with symmetric or positive signs), three noise scales (0.25,1,4). Robust f_scale predefined at 1.345 times known simulation noise SD, not chosen using test data.

## Results

Mean clean test MAE normalized by noise SD, unit scale:

| Contamination | Direction | Squared | Huber | Soft L1 |
|---|---|---:|---:|---:|
| None | — | 0.810746 | 0.810565 | 0.810482 |
| 5%, 8 sigma | Symmetric | 0.846145 | 0.813147 | 0.814018 |
| 5%, 8 sigma | Positive | 0.895861 | 0.816056 | 0.818383 |
| 5%, 20 sigma | Symmetric | 0.996511 | 0.813147 | 0.814100 |
| 5%, 20 sigma | Positive | 1.253188 | 0.816056 | 0.818563 |
| 20%, 8 sigma | Symmetric | 0.944461 | 0.824239 | 0.830187 |
| 20%, 8 sigma | Positive | 1.680971 | 0.886235 | 0.924589 |
| 20%, 20 sigma | Symmetric | 1.430960 | 0.824239 | 0.830744 |
| 20%, 20 sigma | Positive | 4.034075 | 0.886235 | 0.928127 |

Strongest contamination: normalized parameter error squared 4.090598, Huber 0.441440, soft L1 0.549285. Paired Huber MAE improvement 3.147840 (MC SE .023358), roughly 78% lower MAE, but residual bias persists. Clean control little difference.

3,888 converged fits per execution; 17,712 checks passed. Independent OLS, objective, gradient, objective monotonicity and noise-scale equivalence; max normalized gradient 4.17e-8, max scale equivariance delta 6.8e-8. Two complete runs identical.

Limits: synthetic linear model, Gaussian inliers, additive response contamination, known noise scale. Predictor leverage, model misspecification, correlation and estimated scale not covered. Use training information for real scale selection. Unit-scale metrics and paired MC SE only; other scales verify scale behavior, not independent replications. Seeds reused across conditions. Primary reference: [SciPy 1.17.0 least_squares](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.least_squares.html).

## Reproduce

Save audit.py and run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit.py.

```python
import io, contextlib, platform
import numpy as np
import scipy
from scipy.optimize import least_squares

SEEDS=range(20261230,20261278)
SCALES=(.25,1.,4.)
SCENARIOS=[(0,0,"clean")]+[
    (f,m,d) for f in (.05,.20)
    for m in (8,20)
    for d in ("symmetric","positive")
]
LOSSES=("linear","huber","soft_l1")
BETA=np.array([2.,-1.25])
N=100
NT=1024
C=1.345

def costgrad(r,X,c,loss):
    z=(r/c)**2
    if loss=="linear":
        rho=z
        psi=r
    elif loss=="huber":
        rho=np.where(z<=1,z,2*np.sqrt(z)-1)
        psi=np.clip(r,-c,c)
    else:
        rho=2*(np.sqrt(1+z)-1)
        psi=r/np.sqrt(1+z)
    return .5*c*c*rho.sum(), X.T@psi

def run():
    print("Python",platform.python_version(),
          "NumPy",np.__version__,"SciPy",scipy.__version__)
    print("seed_count",len(SEEDS),"n",N,"test_n",NT,
          "scales",SCALES,"f_scale factor",C)
    checks=fit_count=0
    max_gradient=0.
    max_scale_delta=0.
    print("fraction,magnitude,direction,loss,param_norm_error,"
          "mean_function_mae,clean_test_mae,"
          "paired_mae_benefit_vs_ols,paired_mcse")
    for f,m,d in SCENARIOS:
        vals=[]
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            x=rng.uniform(-2,2,N)
            X=np.c_[np.ones(N),x]
            noise=rng.standard_normal(N)
            indices=rng.permutation(N)[:round(f*N)]
            signs=(rng.choice([-1.,1.],len(indices))
                   if d=="symmetric" else np.ones(len(indices)))
            noise[indices]+=m*signs
            xt=rng.uniform(-2,2,NT)
            Xt=np.c_[np.ones(NT),xt]
            et=rng.standard_normal(NT)
            canonical=None
            for sigma in SCALES:
                y=X@BETA+sigma*noise
                yt=Xt@BETA+sigma*et
                ols=np.linalg.lstsq(X,y,rcond=None)[0]
                est=[]
                metrics=[]
                for loss in LOSSES:
                    c=C*sigma
                    fun=lambda b: X@b-y
                    res=least_squares(
                        fun,ols,jac=lambda b:X.copy(),loss=loss,
                        f_scale=c,ftol=1e-12,xtol=1e-12,
                        gtol=1e-12,max_nfev=100
                    )
                    fit_count+=1
                    assert res.success and np.isfinite(res.x).all()
                    value,grad=costgrad(fun(res.x),X,c,loss)
                    init,_=costgrad(fun(ols),X,c,loss)
                    assert value <= init+1e-10*max(1.,init)
                    np.testing.assert_allclose(
                        res.cost,value,rtol=1e-12,atol=1e-12
                    )
                    score=np.max(np.abs(grad))/(N*sigma)
                    assert score<2e-6,(seed,f,m,d,sigma,loss,score)
                    max_gradient=max(max_gradient,score)
                    checks+=4
                    if loss=="linear":
                        np.testing.assert_allclose(
                            res.x,ols,rtol=1e-12,atol=1e-12
                        )
                        checks+=1
                    est.append((res.x-BETA)/sigma)
                    metrics.append([
                        np.linalg.norm(res.x-BETA)/sigma,
                        np.mean(np.abs(Xt@(res.x-BETA)))/sigma,
                        np.mean(np.abs(Xt@res.x-yt))/sigma
                    ])
                if sigma==SCALES[0]:
                    canonical=np.array(est)
                else:
                    delta=np.max(np.abs(np.array(est)-canonical))
                    max_scale_delta=max(max_scale_delta,delta)
                    np.testing.assert_allclose(
                        est,canonical,rtol=0,atol=2e-5
                    )
                    checks+=1
                if sigma==1.:
                    vals.append(metrics)
        arr=np.asarray(vals)
        means=arr.mean(axis=0)
        for i,loss in enumerate(LOSSES):
            benefit=arr[:,0,2]-arr[:,i,2]
            print(f"{f},{m},{d},{loss},{means[i,0]:.6f},"
                  f"{means[i,1]:.6f},{means[i,2]:.6f},"
                  f"{benefit.mean():.6f},"
                  f"{benefit.std(ddof=1)/np.sqrt(len(SEEDS)):.6f}")
    print("fits",fit_count,"checks",checks,
          "max normalized gradient",f"{max_gradient:.3g}",
          "max scale equivariance delta",f"{max_scale_delta:.3g}")

if __name__=="__main__":
    a,b=io.StringIO(),io.StringIO()
    with contextlib.redirect_stdout(a): run()
    with contextlib.redirect_stdout(b): run()
    assert a.getvalue()==b.getvalue()
    print(a.getvalue(),end="")
    print("two complete runs matched exactly")
```

Selected executed output:

```text
Python 3.12.16 NumPy 2.3.5 SciPy 1.17.0
seed_count 48 n 100 test_n 1024 scales (0.25, 1.0, 4.0) f_scale factor 1.345
fraction,magnitude,direction,loss,param_norm_error,mean_function_mae,clean_test_mae,paired_mae_benefit_vs_ols,paired_mcse
0,0,clean,linear,0.131880,0.124189,0.810746,0.000000,0.000000
0,0,clean,huber,0.131005,0.122948,0.810565,0.000181,0.000395
0,0,clean,soft_l1,0.130619,0.122385,0.810482,0.000264,0.000435
0.2,20,positive,linear,4.090598,4.024277,4.034075,0.000000,0.000000
0.2,20,positive,huber,0.441440,0.421428,0.886235,3.147840,0.023358
0.2,20,positive,soft_l1,0.549285,0.527537,0.928127,3.105948,0.021928
fits 3888 checks 17712 max normalized gradient 4.17e-08 max scale equivariance delta 6.8e-08
two complete runs matched exactly
```
