# Logistic probability calibration under prevalence shift: a scikit-learn reproducibility study

Independent study, December 30, 2026

## Question and design

Can a model trained on balanced data retain discrimination while producing miscalibrated probabilities in an imbalanced deployment population?

A logistic regression fit to 10,000 balanced synthetic training observations per seed, with X|Y=0 ~ N(-1,1), X|Y=1 ~ N(1,1). Twelve seeds and five target prevalences generated 1,200,000 test observations across 60 scenarios. Class-conditional distributions were unchanged.

For deployment prior π and training prior .5, compare unchanged p to logistic(logit(p)+logit(π)). Exact oracle posterior logistic(2X+logit(π)).

## Results

Twelve-simulation averages:

| Prevalence | Brier unchanged → corrected | Log loss unchanged → corrected | ECE unchanged → corrected | ROC AUC both |
|---:|---:|---:|---:|---:|
| 1% | .112323 → .008496 | .356346 → .038095 | .220040 → .001062 | .916652 |
| 5% | .112043 → .031866 | .355659 → .117388 | .201681 → .003092 | .922350 |
| 20% | .112351 → .081081 | .356053 → .266569 | .135429 → .005323 | .922230 |
| 50% | .111600 → .111600 | .354486 → .354486 | .007959 → .007959 | .922276 |
| 80% | .112769 → .082217 | .357440 → .269451 | .134216 → .005861 | .920576 |

At 1% prevalence, unchanged mean probability was 23.01%; corrected 0.998%, close to observed 1.008%. Oracle Brier .008489 versus corrected .008496. Both proper scoring rules improved in 12/12 replicates at each shifted prior. Equal-prior control unchanged. ROC AUC identical because correction preserves ranking.

## Reproduce

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0.

```python
import platform, numpy as np, scipy, sklearn
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from collections import defaultdict

N, M = 10000, 20000
prevs=(.01,.05,.2,.5,.8)
rows=defaultdict(list)
checks=0

def ece(y,p):
    b=np.minimum((p*10).astype(int),9)
    n=np.bincount(b,minlength=10)
    obs=np.bincount(b,weights=y,minlength=10)
    pred=np.bincount(b,weights=p,minlength=10)
    return np.abs(obs-pred).sum()/len(y)

def metrics(y,p):
    return [brier_score_loss(y,p),log_loss(y,p),ece(y,p),roc_auc_score(y,p),p.mean()]

for s in range(12):
    rng=np.random.default_rng(20261230+s)
    y0=np.repeat([0,1],N//2)
    x0=rng.normal(2*y0-1,1.)
    fit=LogisticRegression(C=1000,max_iter=2000,tol=1e-10).fit(x0[:,None],y0)
    logits=fit.decision_function(x0[:,None])
    np.testing.assert_allclose(expit(logits),fit.predict_proba(x0[:,None])[:,1],atol=1e-14)
    checks+=N
    for pi in prevs:
        y=(rng.random(M)<pi).astype(int)
        x=rng.normal(2*y-1,1.)
        z=fit.decision_function(x[:,None])
        p=fit.predict_proba(x[:,None])[:,1]
        c=expit(z+logit(pi))
        oracle=expit(2*x+logit(pi))
        np.testing.assert_allclose(c,pi*p/(pi*p+(1-pi)*(1-p)),atol=1e-13)
        checks+=M
        ms=np.array([metrics(y,q) for q in (p,c,oracle)])
        np.testing.assert_allclose(ms[:,3],ms[0,3],atol=1e-12)
        checks+=3
        if pi==.5:
            np.testing.assert_allclose(p,c,atol=1e-14)
            checks+=M
        rows[pi].append(np.c_[ms,np.repeat(y.mean(),3)])

print(platform.python_version(),np.__version__,scipy.__version__,sklearn.__version__)
print("prior method brier logloss ece auc mean_pred empirical_prior")
for pi in prevs:
    arr=np.array(rows[pi])
    for lab, vals in zip(("unchanged","corrected","oracle"),arr.mean(0)):
        print(f"{pi:.2f} {lab} "+" ".join(f"{a:.6f}" for a in vals))
    print("brier_improvement_count",int(np.sum(arr[:,0,0]>arr[:,1,0])),
          "logloss_improvement_count",int(np.sum(arr[:,0,1]>arr[:,1,1])))
    d=arr[:,0,:2]-arr[:,1,:2]
    print("replicate improvement min,max",d.min(0),d.max(0))
print("scenarios",len(prevs)*12,"test_examples",len(prevs)*12*M,"checks",checks)
```

Verified output excerpt:

```text
3.12.16 2.3.5 1.17.0 1.8.0
0.01 unchanged 0.112323 0.356346 0.220040 0.916652 0.230115 0.010075
0.01 corrected 0.008496 0.038095 0.001062 0.916652 0.009982 0.010075
0.01 oracle 0.008489 0.038079 0.001123 0.916652 0.009895 0.010075
scenarios 60 test_examples 1200000 checks 1560180
```

All 1,560,180 numerical and identity checks passed.

## Scope

Correction assumes known target prevalence, unchanged class-conditional distributions and a well-specified source probability model. Does not resolve arbitrary covariate/concept drift, uncertain prevalence or poorly calibrated source scores. ECE depends on ten fixed equally spaced bins. Synthetic results, not clinical or operational evidence; no upstream defect report, PR or peer-reviewed publication claimed.
