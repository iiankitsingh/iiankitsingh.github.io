# Independent random walks: spurious regression and the limits of differencing

Independent reproducibility study, December 2026. This reproduces a known econometric phenomenon with a synthetic comparison, not a novel theorem, library bug, or result about real economic data.

## Design

Generate 5,000 independently drawn pairs of standard Gaussian white-noise series for each length (50, 200, 1,000). Construct independent random walks by cumulative summation of those series. The innovations of the two walks are independent, so there is no predictive relation in the data-generating processes. Compare classical OLS tests of the slope (two-sided nominal 5%) for:

- White-noise levels, the independent-data control;
- White-noise first differences, showing the consequence of unnecessary differencing;
- Random-walk levels;
- Random-walk levels detrended by projecting both variables off an intercept and linear time trend;
- Random-walk first differences, recovering the original independent innovations except the first observation.

Use the same paths across analyses at each length. Classical standard errors use n-2 residual degrees of freedom, or n-3 when a linear trend is projected out. R² for the detrended case is partial R² on detrended variables, not full-model R². Report the usual residual Durbin-Watson statistic as a descriptive diagnostic, not a formal decision rule. No HAC or cointegration test is used.

## Results

| Length | Analysis | Nominal p<0.05 fraction | Median R² | Fraction R²>0.5 | Median Durbin-Watson |
|---:|---|---:|---:|---:|---:|
| 50 | white noise levels | 0.05320 | 0.00987 | 0.00000 | 1.99376 |
| 50 | white noise differences | 0.10380 | 0.01412 | 0.00000 | 2.90997 |
| 50 | random walk levels | 0.66760 | 0.17686 | 0.16200 | 0.29670 |
| 50 | random walk linear-detrended | 0.50200 | 0.08034 | 0.04560 | 0.46134 |
| 50 | random walk first differences | 0.05200 | 0.01005 | 0.00000 | 1.99834 |
| 200 | white noise levels | 0.05460 | 0.00229 | 0.00000 | 2.00219 |
| 200 | white noise differences | 0.11000 | 0.00338 | 0.00000 | 2.97717 |
| 200 | random walk levels | 0.83460 | 0.16555 | 0.16300 | 0.07769 |
| 200 | random walk linear-detrended | 0.74380 | 0.07495 | 0.03540 | 0.12358 |
| 200 | random walk first differences | 0.05300 | 0.00222 | 0.00000 | 2.00129 |
| 1000 | white noise levels | 0.05360 | 0.00046 | 0.00000 | 2.00114 |
| 1000 | white noise differences | 0.10300 | 0.00067 | 0.00000 | 2.99671 |
| 1000 | random walk levels | 0.92140 | 0.16787 | 0.15840 | 0.01559 |
| 1000 | random walk linear-detrended | 0.87880 | 0.08107 | 0.03740 | 0.02452 |
| 1000 | random walk first differences | 0.05280 | 0.00046 | 0.00000 | 2.00141 |

At length 1,000, classical OLS falsely declared a relationship in 92.14% of independent random-walk pairs. The median R² was 0.16787 and 15.84% of the pairs exceeded R²=0.5. Linear detrending did not remove stochastic trends: rejection remained 87.88%. First differences recovered the independent innovations and the rejection rate fell to 5.28%. 

This does not justify mechanically differencing every series: first-differencing independent stationary white noise created serial dependence in both series. The classical rejection rate rose from 5.36% to 10.30% at length 1,000. The regression specification and inference method should match the actual series dynamics. The Monte Carlo standard error for a rate around 5% is approximately 0.31 percentage points; at 50% it is approximately 0.71 percentage points.

## Reproducibility

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Two independent executions produced identical text output. Each used 15,000 independent pairs, 75,000 fits across paired transformations, 12,470,504 numerical checks including exact recovery of innovations to stated floating-point tolerance, scalar SciPy regression oracles, and independent full-model least-squares coefficient and p-value calculations for the detrended case.

Limitations: Gaussian innovations, no drift, no cointegrating relationship, and classical OLS inference only. The study does not test cointegration methods, predict real-world returns, or claim that a particular transformation is correct for an unknown series. Theoretical context: [Phillips, Understanding Spurious Regressions in Econometrics](https://elischolar.library.yale.edu/cowles-discussion-paper-series/997/) (Cowles Foundation discussion paper; later Journal of Econometrics 1986).

## Reproduce

Save as `study.py` and run with the above versions (one BLAS thread used in verification).

```python
import sys, numpy as np, scipy
from scipy.stats import t, linregress
rng=np.random.default_rng(20261231)
R=5000
checks=0
def regress(x,y,detrend=False):
    x=x-x.mean(axis=1,keepdims=True)
    y=y-y.mean(axis=1,keepdims=True)
    n=x.shape[1]
    if detrend:
        time=np.arange(n,dtype=float);time-=time.mean()
        x=x-(x@time)[:,None]*time[None,:]/(time@time)
        y=y-(y@time)[:,None]*time[None,:]/(time@time)
    df=n-3 if detrend else n-2
    xx=(x*x).sum(axis=1);yy=(y*y).sum(axis=1);xy=(x*y).sum(axis=1)
    beta=xy/xx
    resid=y-beta[:,None]*x
    rss=(resid*resid).sum(axis=1)
    stat=beta/np.sqrt(rss/df/xx)
    p=2*t.sf(abs(stat),df)
    r2=xy**2/(xx*yy)
    dw=(np.diff(resid,axis=1)**2).sum(axis=1)/rss
    return beta,p,r2,dw
for n in (50,200,1000):
    a=rng.normal(size=(R,n));b=rng.normal(size=(R,n))
    x=a.cumsum(axis=1);y=b.cumsum(axis=1)
    np.testing.assert_allclose(np.diff(x,axis=1),a[:,1:],atol=5e-13)
    np.testing.assert_allclose(np.diff(y,axis=1),b[:,1:],atol=5e-13)
    checks+=2*R*(n-1)
    for label,u,v,detrend in (
        ('white noise levels',a,b,False),
        ('white noise differences',np.diff(a,axis=1),np.diff(b,axis=1),False),
        ('random walk levels',x,y,False),
        ('random walk linear-detrended',x,y,True),
        ('random walk first differences',np.diff(x,axis=1),np.diff(y,axis=1),False)
    ):
        beta,p,r2,dw=regress(u,v,detrend)
        for i in range(12):
            if not detrend:
                ref=linregress(u[i],v[i])
                np.testing.assert_allclose([beta[i],p[i],r2[i]],[ref.slope,ref.pvalue,ref.rvalue**2],rtol=1e-8,atol=1e-12)
                checks+=3
            else:
                A=np.column_stack([np.ones(u.shape[1]),np.arange(u.shape[1]),u[i]])
                coeff=np.linalg.lstsq(A,v[i],rcond=None)[0];res=v[i]-A@coeff
                se=np.sqrt((res@res)/(n-3)*np.linalg.inv(A.T@A)[-1,-1])
                pp=2*t.sf(abs(coeff[-1]/se),n-3)
                np.testing.assert_allclose([beta[i],p[i]],[coeff[-1],pp],rtol=1e-8,atol=1e-12)
                checks+=2
        print(f"| {n} | {label} | {(p<.05).mean():.5f} | {np.median(r2):.5f} | {(r2>.5).mean():.5f} | {np.median(dw):.5f} |")
print('Python',sys.version.split()[0],'NumPy',np.__version__,'SciPy',scipy.__version__,'independent pairs',3*R,'fits',3*5*R,'checks',checks)

```
