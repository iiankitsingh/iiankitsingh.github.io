# Graphical Lasso objective normalization audit

December 30, 2026 (IST). Independent replication of [scikit-learn issue #35892](https://github.com/scikit-learn/scikit-learn/issues/35892), reported by [FrancoisPgm](https://github.com/FrancoisPgm). The issue is marked Needs Triage and is explicitly not ready for a PR; no upstream submission or comment has been made. The offset was previously discussed in #35869, so it is not claimed as a new discovery.

## Mathematical reference

For an empirical covariance S and positive-definite estimated precision P, the graphical Lasso minimizes the conventional Gaussian negative-log-likelihood objective up to additive constants:

    f(P) = trace(S P) − log(det(P)) + alpha × sum(|P_ij| for i ≠ j)

The dual-gap expression used by the solver is independently evaluated as trace(S P) − p plus the same off-diagonal penalty. This reference evaluates the reported final precision matrix, not an independently solved optimum. A constant shift in the reporting objective does not change its minimizer, although it changes its displayed value.

## Experiment

144 deterministic positive-definite synthetic covariance matrices and penalty configurations: feature dimensions 2, 3, 5, 10; Toeplitz correlations 0, 0.25, 0.6; diagonal rescaling 0.5, 1, 2; penalties 0, 0.01, 0.1, 0.4. Evaluate at both default solver tolerance 1e-4 and tighter 1e-8, with max_iter=500. Compare the final reported objective and dual gap with direct numerical formulas (absolute tolerance 1e-8). The reported offset of 2p log(2π) is subtracted solely for diagnostic comparison; no code is patched. Environment: Python 3.12.16, Linux x86-64, scikit-learn 1.8.0, SciPy 1.17.0, NumPy 2.3.5; OPENBLAS_NUM_THREADS=1. The aggregate results were reproduced twice at each tolerance.

## Results

| Solver tolerance | Configurations | Reported objective matches | Adjusted matches | Dual gap matches | Warnings |
|---|---:|---:|---:|---:|---:|
| 1e-4 | 144 | 0 | 144 | 144 | 0 |
| 1e-8 | 144 | 0 | 144 | 144 | 38 |
| **Total** | **288** | **0** | **288** | **288** | **38** |

At each tolerance, all 36 unpenalized and 108 penalized cases have the same dimension-dependent reporting offset. Across all cases, the maximum adjusted objective discrepancy is 7.11e-15 and the maximum dual-gap discrepancy is 8.89e-16. At the default tolerance the maximum iteration count was 40; at the tighter tolerance it reached 500 with 38 warnings. These warnings are retained and not presented as converged solves; the objective check is valid for the returned iterate irrespective of convergence.

For p=3, alpha=0 and S=I, the public API reports 14.027262398456074 while the conventional objective is 3.0. The difference is the predicted 6 log(2π). This independent evaluation supports the reporting discrepancy already identified by the issue author, with a broad synthetic control of the independently computed gap.

Scope: final reported objective only, coordinate-descent default solver mode and this installed release. No full suite, development source, solver modification, or convergence improvement is claimed. The tight-tolerance warnings are not claimed to be caused by the offset.

## Reproduce

With the stated versions in an isolated environment, run `OPENBLAS_NUM_THREADS=1 python audit.py 1e-4` and `OPENBLAS_NUM_THREADS=1 python audit.py 1e-8`. Repeat each and compare JSON. All inputs are synthetic.

```python
import json, platform, warnings, sys
TOL=float(sys.argv[1]) if len(sys.argv)>1 else 1e-8
import numpy as np
import scipy
import sklearn
from sklearn.covariance import graphical_lasso

rows=[]
for p in [2,3,5,10]:
    for rho in [0.,.25,.6]:
        for scale in [.5,1.,2.]:
            # SPD covariance: Toeplitz correlation transformed by diagonal scales.
            v=np.linspace(.75,1.25,p)*scale
            idx=np.arange(p)
            S=rho**np.abs(idx[:,None]-idx[None,:])*np.outer(v,v)
            for alpha in [0.,.01,.1,.4]:
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter("always")
                    cov,P,costs,niter=graphical_lasso(
                        S,alpha=alpha,tol=TOL,max_iter=500,
                        return_costs=True,return_n_iter=True)
                arr=np.asarray(costs)
                cost,gap=arr if arr.ndim==1 else arr[-1]
                sign,logdet=np.linalg.slogdet(P)
                assert sign>0
                penalty=alpha*np.sum(np.abs(P-np.diag(np.diag(P))))
                target=np.sum(S*P.T)-logdet+penalty
                expected_gap=np.sum(S*P.T)-p+penalty
                constant=2*p*np.log(2*np.pi)
                rows.append(dict(p=p,rho=rho,scale=scale,alpha=alpha,
                    cost=float(cost),expected=float(target),corrected=float(cost-constant),
                    gap=float(gap),expected_gap=float(expected_gap),
                    inverse_error=float(np.max(np.abs(cov@P-np.eye(p)))),
                    warnings=len(ws),niter=int(niter)))
def summary(rs):
    return dict(n=len(rs),
        baseline_matches=sum(abs(r["cost"]-r["expected"])<=1e-8 for r in rs),
        adjusted_matches=sum(abs(r["corrected"]-r["expected"])<=1e-8 for r in rs),
        gap_matches=sum(abs(r["gap"]-r["expected_gap"])<=1e-8 for r in rs),
        max_adjusted_error=max(abs(r["corrected"]-r["expected"]) for r in rs),
        max_gap_error=max(abs(r["gap"]-r["expected_gap"]) for r in rs),
        warnings=sum(r["warnings"] for r in rs),
        max_iterations=max(r["niter"] for r in rs))
out=dict(python=platform.python_version(),arch=platform.machine(),numpy=np.__version__,
    scipy=scipy.__version__,sklearn=sklearn.__version__,
    tol=TOL,total=summary(rows),zero=summary([r for r in rows if r["alpha"]==0]),
    penalized=summary([r for r in rows if r["alpha"]>0]),
    by_p={str(p):summary([r for r in rows if r["p"]==p]) for p in [2,3,5,10]},
    sample=next(r for r in rows if r["p"]==3 and r["alpha"]==.1 and r["rho"]==.6 and r["scale"]==1))
print(json.dumps(out,indent=2,sort_keys=True))

```
