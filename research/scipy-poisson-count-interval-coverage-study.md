# Confidence intervals for rare Poisson counts: coverage and width

Independent statistical reproducibility study · 2026-12-30

Compared nominal 95% Garwood (inverted exact Poisson tails), Wald (normal approximation, lower clipped at zero) and Score (inversion using hypothesized mean variance) intervals. Exact probabilities at 511 means, zero through 200; separate seeded simulation 1.2 million observations at 12 means.

| Mean | Garwood coverage | Wald coverage | Score coverage | Expected widths G/W/S |
|---:|---:|---:|---:|---:|
|.01|99.005%|.995%|99.005%|3.707/.030/3.858|
|.1|99.532%|9.516%|90.484%|3.873/.290/4.004|
|.5|98.561%|39.330%|90.980%|4.568/1.354/4.620|
|1|98.101%|63.153%|91.970%|5.359/2.512/5.321|
|5|97.957%|86.990%|96.143%|9.832/8.358/9.393|
|20|95.680%|94.751%|94.428%|18.563/17.418/17.842|
|100|95.468%|94.504%|94.912%|40.214/39.150/39.339|
|200|95.237%|94.627%|94.832%|56.446/55.401/55.535|

Grid minimum Garwood 95.029%, no grid means below 95%; Wald minimum 0.995%, 484/511 below; Score minimum 84.092%, 203/511 below. Wald degenerates to [0,0] when observed count zero, explaining severe undercoverage at small positive means. Garwood generally wider and conservative. 11,462 numerical/reference checks and 36 simulation comparisons passed.

## Reproduce

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

```python
import platform
import numpy as np
import scipy
from scipy import stats

alpha=.05
z=stats.norm.ppf(1-alpha/2)
k=np.arange(601)
gar_lo=np.zeros_like(k,dtype=float)
gar_lo[1:]=stats.chi2.ppf(alpha/2,2*k[1:])/2
gar_hi=stats.chi2.ppf(1-alpha/2,2*(k+1))/2
methods={
    "Garwood": (gar_lo,gar_hi),
    "Wald": (np.maximum(0,k-z*np.sqrt(k)),k+z*np.sqrt(k)),
    "Score": (((np.sqrt(4*k+z*z)-z)/2)**2,
              ((np.sqrt(4*k+z*z)+z)/2)**2),
}
selected=np.array([0,.01,.1,.5,1,2,5,10,20,50,100,200])
grid=np.unique(np.r_[selected,np.geomspace(.01,200,501)])
R=100000
rng=np.random.default_rng(20261230)
results={}
checks=0
sim_checks=0
np.testing.assert_allclose(stats.poisson.sf(k[1:]-1,gar_lo[1:]),alpha/2,atol=2e-13)
np.testing.assert_allclose(stats.poisson.cdf(k,gar_hi),alpha/2,atol=2e-13)
checks+=2*len(k)-1
for name,(lo,hi) in methods.items():
    assert np.all(lo<=hi) and np.all(lo>=0)
    checks+=2*len(k)
    records=[]
    for lam in grid:
        p=stats.poisson.pmf(k,lam)
        tail=stats.poisson.sf(k[-1],lam)
        assert tail<1e-13
        assert abs(p.sum()+tail-1)<3e-12
        checks+=2
        ok=(lo<=lam)&(lam<=hi)
        coverage=p[ok].sum()
        width=np.dot(hi-lo,p)
        ix=np.flatnonzero(ok)
        if len(ix):
            assert np.all(np.diff(ix)==1)
            via_cdf=stats.poisson.cdf(ix[-1],lam)-stats.poisson.cdf(ix[0]-1,lam)
        else:
            via_cdf=0
        np.testing.assert_allclose(coverage,via_cdf,atol=3e-12)
        checks+=2
        if name=="Garwood":
            assert coverage>=1-alpha-3e-12
            checks+=1
        records.append((lam,coverage,width))
    results[name]=np.array(records)

print(platform.python_version(),np.__version__,scipy.__version__)
print("k formula lambda coverage mean_width simulated_coverage")
for lam in selected:
    x=rng.poisson(lam,R)
    assert x.max()<=k[-1]
    checks+=1
    for name,(lo,hi) in methods.items():
        row=results[name][np.where(grid==lam)[0][0]]
        observed=np.mean((lo[x]<=lam)&(lam<=hi[x]))
        expected=row[1]
        se=np.sqrt(expected*(1-expected)/R) if expected < 1 else 0.
        assert abs(observed-expected)<=6*se+.0001
        sim_checks+=1
        print(name,*[f"{v:.6f}" for v in (lam,expected,row[2],observed)])
for name,a in results.items():
    j=np.argmin(a[:,1])
    print("minimum",name,*[f"{v:.6f}" for v in a[j,:2]],
          "coverage_below_0.95",int((a[:,1]<.95-1e-12).sum()))
print("grid",len(grid),"sim_draws",len(selected)*R,"checks",checks,"sim_checks",sim_checks)
```

Verified output excerpt:

```text
3.12.16 2.3.5 1.17.0
Garwood 0.100000 0.995321 3.872543 0.995070
Wald 0.100000 0.095163 0.290412 0.096490
Score 0.100000 0.904837 4.004231 0.903510
Garwood 1.000000 0.981012 5.359011 0.980600
Wald 1.000000 0.631526 2.511539 0.630710
Score 1.000000 0.919699 5.320524 0.918970
minimum Garwood 104.030819 0.950290 coverage_below_0.95 0
minimum Wald 0.010000 0.009950 coverage_below_0.95 484
minimum Score 0.173259 0.840920 coverage_below_0.95 203
grid 511 sim_draws 1200000 checks 11462 sim_checks 36
```

## Limitations

Single Poisson count, known exposure, no overdispersion. Divide endpoints by known exposure for a rate. Not evidence for clustered, zero-inflated or uncertain exposure. Grid minima are not global extrema. Discreteness causes nonmonotonic coverage and exact 95% coverage generally unattainable without randomization. Independent methodological study, not upstream defect report, contribution or peer-reviewed publication.
