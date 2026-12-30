# Double robustness under weak overlap and propensity clipping

**Independent causal-inference simulation · 30 December 2026**

## Question

How do fixed, deliberately misspecified nuisance functions and clipping affect the augmented inverse-probability weighted (AIPW) estimate of an average treatment effect? This is a controlled illustration of the double-robust property, not empirical causal evidence or a new causal estimator.

## Model and procedure

A synthetic confounder X is uniformly distributed among three categories, with baseline outcome means (0,1,3), treatment effects (1,1.5,2), and additive independent standard normal noise. The true average treatment effect is 1.5. Assignment is Bernoulli, with true probabilities (q,0.5,1-q) for q=0.2,0.05,0.01. Conditional exchangeability and positivity hold by construction. No actual personal, clinical or commercial data is used.

For treatment indicator T, observed Y, working propensity p and working outcome means a(X), b(X), compute the average of scores b-a + T(Y-b)/p - (1-T)(Y-a)/(1-p). Compare six configurations: both nuisance functions exact; exact propensity only; exact outcome functions only; both wrong; true propensity clipped to [0.1,0.9] with wrong outcomes; and the same clipping with exact outcomes. Working wrong propensity is fixed at 0.5; wrong outcome means are fixed at unconditional potential-outcome means. None are fitted or cross-fitted from sample data. Confidence intervals use the empirical score standard deviation divided by sqrt(n) and a 1.95996 multiplier.

Python 3.12.16, NumPy 2.3.5, seed 20261230. Generate 5,000 independent datasets for each of nine (n,q) settings, sharing each dataset across six estimators (45,000 datasets and 270,000 estimates per run). Direct analytical enumeration of all six (X,T) pairs predicts each score's exact mean and variance, integrating the normal noise analytically. The simulation's mean and SD were checked against analytical moments; independent scalar code checked score calculations. All 1,224 checks passed per run; two runs gave byte-identical JSON.

## Results at n=500

| q | Working specification | True bias | Simulation bias | RMSE | Coverage (nominal 95%) |
|---:|---|---:|---:|---:|---:|
| 0.20 | both correct | 0.000 | -0.002 | 0.107 | 94.82% |
| 0.20 | propensity correct | 0.000 | -0.001 | 0.190 | 95.28% |
| 0.20 | outcome correct | 0.000 | -0.002 | 0.091 | 94.98% |
| 0.20 | both wrong | 1.400 | 1.399 | 1.407 | 0.00% |
| 0.20 | clipped propensity wrong outcome | 0.000 | -0.001 | 0.190 | 95.28% |
| 0.20 | clipped propensity correct outcome | 0.000 | -0.002 | 0.107 | 94.82% |
| 0.05 | both correct | 0.000 | -0.003 | 0.179 | 95.10% |
| 0.05 | propensity correct | 0.000 | -0.002 | 0.342 | 93.44% |
| 0.05 | outcome correct | 0.000 | -0.000 | 0.092 | 94.26% |
| 0.05 | both wrong | 2.100 | 2.099 | 2.104 | 0.00% |
| 0.05 | clipped propensity wrong outcome | 0.648 | 0.647 | 0.674 | 11.44% |
| 0.05 | clipped propensity correct outcome | 0.000 | -0.001 | 0.108 | 94.78% |
| 0.01 | both correct | 0.000 | -0.002 | 0.368 | 98.08% |
| 0.01 | propensity correct | 0.000 | 0.001 | 0.743 | 84.70% |
| 0.01 | outcome correct | 0.000 | -0.001 | 0.091 | 94.82% |
| 0.01 | both wrong | 2.287 | 2.286 | 2.289 | 0.00% |
| 0.01 | clipped propensity wrong outcome | 1.167 | 1.166 | 1.172 | 0.00% |
| 0.01 | clipped propensity correct outcome | 0.000 | -0.001 | 0.077 | 95.08% |

At the weakest overlap (q=0.01), exact propensity with wrong outcomes is theoretically unbiased but noisy (RMSE 0.743, 84.70% normal-interval coverage). Clipping to 0.1 reduces its variance while introducing an analytical bias of 1.166667 and coverage falls to zero. Clipping with exact outcome functions remains unbiased in this contrived experiment. At q=0.2 clipping changes nothing, giving an exact negative control. If both models are wrong, double robustness does not protect against bias.

With exact outcome functions (an oracle advantage), even an incorrect constant propensity can have lower variance; this **does not** justify deliberately misspecifying a propensity model in a fitted real-world analysis. In practice outcome-model estimation adds uncertainty, and weak overlap can make an apparently correct outcome model unreliable. The experiment does not validate estimated nuisance learners, cross-fitting, unmeasured-confounding adjustment, treatment policies or arbitrary clipping choices. Neither asymptotic unbiasedness nor numerical agreement guarantees valid finite-sample confidence intervals. At 5,000 repetitions, maximum binomial Monte Carlo standard error of an estimated coverage proportion is about 0.71 percentage points.

Background: Bang and Robins (2005), [Doubly robust estimation in missing data and causal inference models](https://doi.org/10.1111/j.1541-0420.2005.00377.x). The simulation is an independent illustration; no endorsement or upstream contribution is claimed.

## Reproduction

Save audit.py below and run twice. The JSON reports all 54 configurations, analytical biases, empirical and oracle standard deviations, RMSE and coverage.
```python
"""Synthetic AIPW stress test with fixed nuisance functions and known ATE."""
import json, math, sys
import numpy as np

SEED=20261230
R=5000
TRUTH=1.5
rng=np.random.default_rng(SEED)
m0=np.array([0.,1.,3.])
m1=m0+np.array([1.,1.5,2.])
wrong0=np.full(3,m0.mean())
wrong1=np.full(3,m1.mean())
results=[]
checks=0

def moments(e, p, a, b):
    # Analytic mean and variance by enumerating all six (X,T) possibilities.
    mean=second=0.
    for j in range(3):
        for t,prob in ((0,1-e[j]),(1,e[j])):
            mu=m1[j] if t else m0[j]
            coeff=1/p[j] if t else -1/(1-p[j])
            pred=b[j] if t else a[j]
            score=b[j]-a[j]+coeff*(mu-pred)
            weight=prob/3
            mean+=weight*score
            second+=weight*(score**2+coeff**2) # residual noise N(0,1)
    return mean,second-mean**2

for low in (.2,.05,.01):
    e=np.array([low,.5,1-low])
    modes={
        "both_correct":(e,m0,m1),
        "propensity_correct":(e,wrong0,wrong1),
        "outcome_correct":(np.full(3,.5),m0,m1),
        "both_wrong":(np.full(3,.5),wrong0,wrong1),
        "clipped_propensity_wrong_outcome":(np.clip(e,.1,.9),wrong0,wrong1),
        "clipped_propensity_correct_outcome":(np.clip(e,.1,.9),m0,m1),
    }
    for n in (100,500,2000):
        estimates={name:[] for name in modes}
        counts={name:0 for name in modes}
        ses={name:[] for name in modes}
        for start in range(0,R,250):
            x=rng.integers(0,3,size=(250,n))
            t=rng.random(x.shape)<e[x]
            y=np.where(t,m1[x],m0[x])+rng.normal(size=x.shape)
            for name,(p,a,b) in modes.items():
                scores=b[x]-a[x]+t*(y-b[x])/p[x]-(~t)*(y-a[x])/(1-p[x])
                est=scores.mean(axis=1)
                se=scores.std(axis=1,ddof=1)/math.sqrt(n)
                assert np.isfinite(scores).all()
                # Independent scalar score on first observation of each batch.
                j=int(x[0,0]);treated=bool(t[0,0]);outcome=float(y[0,0])
                scalar=(float(b[j]-a[j])+(outcome-float(b[j]))/float(p[j]) if treated
                        else float(b[j]-a[j])-(outcome-float(a[j]))/(1-float(p[j])))
                assert math.isclose(scalar,scores[0,0],rel_tol=1e-12,abs_tol=1e-12)
                checks+=1
                estimates[name].extend(est)
                ses[name].extend(se)
                counts[name]+=int(np.count_nonzero(np.abs(est-TRUTH)<=1.959963984540054*se))
        for name,(p,a,b) in modes.items():
            target,var=moments(e,p,a,b)
            vals=np.array(estimates[name])
            bias=vals.mean()-TRUTH
            mcse=math.sqrt(var/(n*R))
            expected_sd=math.sqrt(var/n)
            assert abs(vals.mean()-target) <= 5*mcse,(low,n,name,target,vals.mean(),mcse)
            assert abs(vals.std(ddof=1)/expected_sd-1)<.08,(low,n,name)
            if name in ("both_correct","propensity_correct","outcome_correct","clipped_propensity_correct_outcome"):
                assert math.isclose(target,TRUTH,abs_tol=1e-12)
            checks+=3 if name in ("both_correct","propensity_correct","outcome_correct","clipped_propensity_correct_outcome") else 2
            results.append(dict(min_true_propensity=low,n=n,method=name,theoretical_bias=round(target-TRUTH,6),
                                simulation_bias=round(float(bias),6),rmse=round(float(np.sqrt(np.mean((vals-TRUTH)**2))),6),
                                coverage=round(counts[name]/R,6),empirical_sd=round(float(vals.std(ddof=1)),6),
                                oracle_sd=round(expected_sd,6),mean_se=round(float(np.mean(ses[name])),6)))
print(json.dumps(dict(python=sys.version.split()[0],numpy=np.__version__,seed=SEED,experiments=3*3*R,estimates=3*3*R*6,
                      checks=checks,results=results),indent=2))

```
