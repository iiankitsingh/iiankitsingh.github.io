# Selectively verified labels: evaluating classifier AUROC when ground truth is missing

Independent synthetic study, December 2026. Consider a fictitious quality-inspection score where verification is costly and only selected records receive a ground-truth label. This is a methodological audit, not a claim about a real application, diagnosis, or upstream software defect.

## Design

For each of four label-verification mechanisms, simulate 800 independent populations of 4,000 records. Binary labels have prevalence 0.20; the fixed score conditional on label Y is Gaussian with mean Y and standard deviation one. The population AUROC is Phi(1/sqrt(2)) = 0.76024994.

- MCAR (completely random verification): verify each record with probability 0.40.
- MAR moderate: probability 0.80 at score >=0.5, otherwise 0.10.
- MAR weak: probability 0.80 at score >=0.5, otherwise 0.02.
- MNAR (verification depends on unobserved label): start with MAR moderate but change low-score positive verification to 0.025 and high-score negative verification to 0.40.

For a given dataset compare the full-label empirical reference to the verified-only estimate, score-only inverse-probability weighting (IPW), true-mechanism oracle IPW, and score-only weights with probabilities floored at 0.10. The score-only mechanism is known and correct for MAR but intentionally misspecified for MNAR. The oracle knows the true verification probabilities, including label dependence in MNAR, information unavailable from the observed subset alone. Weighted AUROC compares every positive-negative pair with product weights, giving half credit for tied scores, and normalizes by total positive and negative weights. Prevalence uses the ratio of observed weighted label sum to total weight.

## Results

| Mechanism | Estimator | Mean AUROC | Bias vs full dataset | AUROC RMSE | Mean prevalence | Prevalence bias |
|---|---|---:|---:|---:|---:|---:|
| MCAR | naive | 0.760020 | -0.000229 | 0.011289 | 0.199687 | -0.000188 |
| MCAR | score-only IPW | 0.760020 | -0.000229 | 0.011289 | 0.199687 | -0.000188 |
| MCAR | oracle IPW | 0.760020 | -0.000229 | 0.011289 | 0.199687 | -0.000188 |
| MCAR | clipped score-only IPW | 0.760020 | -0.000229 | 0.011289 | 0.199687 | -0.000188 |
| MAR moderate | naive | 0.704483 | -0.055467 | 0.056961 | 0.315672 | +0.115609 |
| MAR moderate | score-only IPW | 0.760364 | +0.000414 | 0.021648 | 0.200047 | -0.000016 |
| MAR moderate | oracle IPW | 0.760364 | +0.000414 | 0.021648 | 0.200047 | -0.000016 |
| MAR moderate | clipped score-only IPW | 0.760364 | +0.000414 | 0.021648 | 0.200047 | -0.000016 |
| MAR weak | naive | 0.672364 | -0.087602 | 0.089031 | 0.348623 | +0.148791 |
| MAR weak | score-only IPW | 0.766447 | +0.006482 | 0.051061 | 0.198535 | -0.001297 |
| MAR weak | oracle IPW | 0.766447 | +0.006482 | 0.051061 | 0.198535 | -0.001297 |
| MAR weak | clipped score-only IPW | 0.721668 | -0.038298 | 0.045016 | 0.295442 | +0.095610 |
| MNAR | naive | 0.776108 | +0.015680 | 0.020459 | 0.420884 | +0.221068 |
| MNAR | score-only IPW | 0.899014 | +0.138586 | 0.139649 | 0.184883 | -0.014933 |
| MNAR | oracle IPW | 0.765129 | +0.004701 | 0.042818 | 0.199260 | -0.000556 |
| MNAR | clipped score-only IPW | 0.899014 | +0.138586 | 0.139649 | 0.184883 | -0.014933 |

Verification rates (MCAR, moderate MAR, weak MAR, MNAR) were 40.02%, 37.04%, 32.03%, and 26.59%, respectively. With moderate score-based selection, naive AUROC averaged 0.704483 despite a full-label AUROC near 0.75995. Correct IPW restored the mean estimate to 0.760364.

With weak overlap, IPW reduced mean bias but had higher variability; flooring a true 0.02 probability at 0.10 reduced AUROC RMSE from 0.051061 to 0.045016 while reintroducing downward bias and materially inflating estimated prevalence. This is a bias-variance trade-off, not a universally preferred correction.

With MNAR selection, misspecified score-only weighting inflated mean AUROC to 0.899014 vs 0.760428 full-label, worse than naive evaluation. Oracle weighting reached 0.765129 with a nonzero finite-sample ratio bias and variance. Apparent prevalence close to the truth is not proof that discrimination estimates are accurate. Randomly verifying a prespecified subset with adequate inclusion probabilities is important when designing future label audits; unknown outcome-dependent verification requires justified assumptions or additional information.

## Verification and scope

Two executions produced identical text on Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Each used 3,200 independent datasets, 12.8 million records, and 26,208 explicit assertions including independently enumerated pairwise weighted AUROC with ties, weight-scale invariance, valid metric ranges, and scalar pairwise comparisons for recorded verification cases. The ratio-weighted estimators are not asserted to be exactly unbiased in finite samples. No propensity estimation, uncertainty intervals, correlated labels, multiple classes, or real outcomes are included.

Background: [Gray, Begg and Greenes, selection-biased ROC verification (1984)](https://pubmed.ncbi.nlm.nih.gov/6472063/); [scikit-learn sample-weighted ROC AUC API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) (not used as the implementation here).

## Reproduce

Save as `study.py` and execute with the versions above. No external data required.

```python
import sys, numpy as np, scipy
from scipy.stats import norm
rng=np.random.default_rng(20261231)
R,N=800,4000
checks=0
def auc(y,s,w):
    order=np.argsort(s,kind='stable');y,s,w=y[order],s[order],w[order]
    starts=np.r_[0,1+np.flatnonzero(s[1:]!=s[:-1])]
    pos=np.add.reduceat(w*y,starts)
    neg=np.add.reduceat(w*(1-y),starts)
    if pos.sum()==0 or neg.sum()==0: return np.nan
    return np.dot(pos,np.cumsum(neg)-.5*neg)/(pos.sum()*neg.sum())
def scalar_auc(y,s,w):
    p=y==1;n=~p; dd=s[p,None]-s[n][None,:]
    return np.sum(w[p,None]*w[n][None,:]*((dd>0)+.5*(dd==0)))/(w[p].sum()*w[n].sum())
for i in range(256):
    y=rng.integers(0,2,48);s=rng.integers(-3,4,48);w=rng.uniform(.1,10,48)
    np.testing.assert_allclose(auc(y,s,w),scalar_auc(y,s,w),rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(auc(y,s,7*w),auc(y,s,w),rtol=1e-12,atol=1e-14)
    checks+=2
for case in ('MCAR','MAR moderate','MAR weak','MNAR'):
    rows=[]; tested=[]
    for i in range(R):
        y=(rng.random(N)<.2).astype(int)
        s=rng.normal(y,1)
        p0=np.full(N,.4) if case=='MCAR' else np.where(s>=.5,.8,.10 if case!='MAR weak' else .02)
        p=p0.copy()
        if case=='MNAR':
            p=np.where((s<.5)&(y==1),.025,p)
            p=np.where((s>=.5)&(y==0),.4,p)
        mask=rng.random(N)<p
        full=auc(y,s,np.ones(N)); fullprev=y.mean()
        # All weighting strategies on same selective labels.
        variants=[np.ones(mask.sum()),1/p0[mask],1/p[mask],1/np.maximum(p0[mask],.10)]
        row=[]
        for w in variants:
            value=auc(y[mask],s[mask],w)
            prev=np.average(y[mask],weights=w)
            assert 0<=value<=1 and 0<=prev<=1
            checks+=2
            if i<6:
                np.testing.assert_allclose(value,scalar_auc(y[mask],s[mask],w),rtol=1e-12,atol=1e-14)
                checks+=1
            row.append([value,prev])
        rows.append([[full,fullprev]]+row);tested.append(mask.mean())
    a=np.array(rows)
    # Finite-population comparison, not independent test cohorts.
    print(case,'verified fraction',np.mean(tested),'full AUC',a[:,0,0].mean(),'full prevalence',a[:,0,1].mean())
    for j,name in enumerate(('naive','score-only IPW','oracle IPW','clipped score-only IPW'),1):
        err=a[:,j,:]-a[:,0,:]
        print(f"| {case} | {name} | {a[:,j,0].mean():.6f} | {err[:,0].mean():+.6f} | {np.sqrt(np.mean(err[:,0]**2)):.6f} | {a[:,j,1].mean():.6f} | {err[:,1].mean():+.6f} |")
print('analytic population AUC',norm.cdf(1/np.sqrt(2)))
print('Python',sys.version.split()[0],'NumPy',np.__version__,'SciPy',scipy.__version__,'datasets',4*R,'records',4*R*N,'checks',checks)

```
