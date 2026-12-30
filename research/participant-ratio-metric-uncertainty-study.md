# A/B ratio metrics: event-level versus participant-level uncertainty

**Independent simulation and reproducibility note · 30 December 2026**

## Question

When a product experiment randomizes participants but records many events per participant, can treating every event as independent make confidence intervals too narrow? This tests a specific synthetic model, not a production experiment or an upstream software defect.

## Design

The two arms share the same data-generating process, so the population difference in event-weighted conversion rate is exactly zero. Each arm has 30, 100 or 400 independent participants. Each participant has either 12 events or an independently drawn number of events (2 or 30, equally likely). In the independent-event control every participant has probability 0.25. Otherwise a participant's latent probability is drawn from Beta(0.25c, 0.75c) for c=100, 10, or 2; conditional on that probability, successes are binomial. The resulting within-participant event correlation is 1/(c+1), while exposure and probability are independent.

For each arm, write K_i for successes, M_i for events and r=sum(K_i)/sum(M_i). Compare the conventional independent-event variance estimate r(1-r)/sum(M_i) with the participant-level delta variance estimate var(K_i-r M_i)/(n mean(M_i)^2), using sample variance. The 95% two-sided normal interval for the difference sums the two arm variances. This is an event-weighted estimand, not a mean of participant percentages.

Two identical seeded runs in Python 3.12.16 and NumPy 2.3.5 each generated 72,000 complete experiments (24 settings, 3,000 each). An independent scalar calculation using Python's statistics module matched the vectorized rates and variances in 1,728 checks. Replay output matched byte for byte.

## Results

At 100 participants per arm, with mixed 2/30 event counts and correlation 1/3, nominal 95% event-independent intervals covered zero only **46.17%** of simulated experiments, compared with **94.40%** for participant-level delta intervals. Mean interval widths were 6.00 vs 18.96 percentage points. Without intra-participant dependence, both approaches were near nominal coverage in the same design (94.43% vs 93.93%). These are Monte Carlo estimates with finite uncertainty; 3,000 replicates give a maximum binomial Monte Carlo standard error of approximately 0.91 percentage points, and about 0.40 at 95% coverage.

| Participants/arm | Events | Correlation | Event-iid coverage | Unit-delta coverage | Event-iid width | Unit-delta width |
|---:|---|---:|---:|---:|---:|---:|
| 30 | equal-12 | 0.0000 | 95.10% | 94.57% | 12.63 pp | 12.60 pp |
| 30 | equal-12 | 0.0099 | 93.23% | 93.70% | 12.63 pp | 13.28 pp |
| 30 | equal-12 | 0.0909 | 81.70% | 94.00% | 12.61 pp | 17.80 pp |
| 30 | equal-12 | 0.3333 | 62.67% | 94.30% | 12.55 pp | 27.21 pp |
| 30 | mix-2-30 | 0.0000 | 94.97% | 93.80% | 11.07 pp | 10.85 pp |
| 30 | mix-2-30 | 0.0099 | 91.90% | 93.17% | 11.08 pp | 12.23 pp |
| 30 | mix-2-30 | 0.0909 | 70.57% | 94.03% | 11.04 pp | 20.07 pp |
| 30 | mix-2-30 | 0.3333 | 46.47% | 93.70% | 10.93 pp | 33.98 pp |
| 100 | equal-12 | 0.0000 | 95.10% | 95.07% | 6.93 pp | 6.92 pp |
| 100 | equal-12 | 0.0099 | 94.03% | 95.23% | 6.92 pp | 7.29 pp |
| 100 | equal-12 | 0.0909 | 82.97% | 94.77% | 6.92 pp | 9.78 pp |
| 100 | equal-12 | 0.3333 | 62.80% | 94.80% | 6.91 pp | 14.94 pp |
| 100 | mix-2-30 | 0.0000 | 94.43% | 93.93% | 6.02 pp | 5.99 pp |
| 100 | mix-2-30 | 0.0099 | 92.00% | 94.47% | 6.02 pp | 6.74 pp |
| 100 | mix-2-30 | 0.0909 | 69.90% | 94.43% | 6.02 pp | 11.14 pp |
| 100 | mix-2-30 | 0.3333 | 46.17% | 94.40% | 6.00 pp | 18.96 pp |
| 400 | equal-12 | 0.0000 | 95.57% | 95.47% | 3.46 pp | 3.46 pp |
| 400 | equal-12 | 0.0099 | 93.20% | 94.70% | 3.46 pp | 3.65 pp |
| 400 | equal-12 | 0.0909 | 83.13% | 94.90% | 3.46 pp | 4.90 pp |
| 400 | equal-12 | 0.3333 | 64.13% | 95.37% | 3.46 pp | 7.48 pp |
| 400 | mix-2-30 | 0.0000 | 95.13% | 95.13% | 3.00 pp | 3.00 pp |
| 400 | mix-2-30 | 0.0099 | 92.17% | 95.30% | 3.00 pp | 3.38 pp |
| 400 | mix-2-30 | 0.0909 | 70.40% | 95.33% | 3.00 pp | 5.59 pp |
| 400 | mix-2-30 | 0.3333 | 47.37% | 95.27% | 3.00 pp | 9.52 pp |

The loss of coverage grows as within-participant dependence or exposure heterogeneity increases. Under equal exposure m and the beta-binomial model, conditional counts have variance m p(1-p)[1+(m-1)rho], explaining why an event-iid calculation understates uncertainty when rho>0. The participant-level interval is asymptotic and may still miss nominal coverage in small or difficult samples. This study does not cover interference, missingness, sequential testing, treatment-altered exposure, correlation between exposure and propensity, or different randomization designs. It cannot determine the best estimator for every live experiment.

Reference for the general ratio-metric delta approach: Deng, Knoblich and Lu (2018), [Applying the Delta Method in Metric Analytics](https://arxiv.org/abs/1803.06336). This is an independent synthetic demonstration, not a replication of proprietary data or an endorsement from the authors.

## Replay

Save this script as audit.py and run twice. The JSON includes all settings and should match exactly under the stated environment.
```python
"""Independent synthetic A/B ratio-interval audit."""
import json
import math
import statistics as st
import sys
import numpy as np

SEED = 20261230
REPS = 3000
Z = 1.959963984540054
P = .25
rng = np.random.default_rng(SEED)
rows=[]
scalar_checks=0

def rates(k, m):
    n = m.shape[1]
    r = k.sum(axis=1) / m.sum(axis=1)
    iid = r*(1-r)/m.sum(axis=1)
    residuals = k-r[:,None]*m
    cluster = residuals.var(axis=1, ddof=1)/(n*m.mean(axis=1)**2)
    return r, iid, cluster

for n in (30, 100, 400):
    for exposure in ("equal-12","mix-2-30"):
        for concentration in (None, 100, 10, 2):
            valid={name:0 for name in ("iid","unit_delta")}
            widths={name:0.0 for name in valid}
            empirical=[]
            for first in range(0,REPS,250):
                size=min(250,REPS-first)
                arms=[]
                for arm in range(2):
                    m=np.full((size,n),12) if exposure=="equal-12" else rng.choice([2,30],size=(size,n))
                    p=np.full(m.shape,P) if concentration is None else rng.beta(P*concentration,(1-P)*concentration,size=m.shape)
                    k=rng.binomial(m,p)
                    r, v_iid, v_cluster = rates(k,m)
                    assert np.isfinite(r).all() and (v_iid>=0).all() and (v_cluster>=0).all()
                    # Independent scalar calculation on one randomly generated fixture per arm/batch.
                    kk,mm=map(list,(k[0],m[0]))
                    rr=sum(map(int,kk))/sum(map(int,mm))
                    zz=[int(a)-rr*int(b) for a,b in zip(kk,mm)]
                    v0=rr*(1-rr)/sum(map(int,mm))
                    v1=st.variance(zz)/(n*st.mean(map(int,mm))**2)
                    assert math.isclose(rr,r[0],abs_tol=1e-13)
                    assert math.isclose(v0,v_iid[0],abs_tol=1e-13)
                    assert math.isclose(v1,v_cluster[0],abs_tol=1e-13)
                    scalar_checks+=3
                    arms.append((r,v_iid,v_cluster))
                diff=arms[1][0]-arms[0][0]
                empirical.extend(diff.tolist())
                for j,name in ((1,"iid"),(2,"unit_delta")):
                    half=Z*np.sqrt(arms[0][j]+arms[1][j])
                    valid[name]+=np.count_nonzero(np.abs(diff)<=half)
                    widths[name]+=float(np.sum(2*half))
            rows.append({"participants_per_arm":n,"exposure":exposure,"beta_concentration":concentration,
                         "icc":0 if concentration is None else 1/(concentration+1),
                         "iid_coverage":round(valid["iid"]/REPS,6),
                         "unit_delta_coverage":round(valid["unit_delta"]/REPS,6),
                         "iid_mean_width":round(widths["iid"]/REPS,6),
                         "unit_delta_mean_width":round(widths["unit_delta"]/REPS,6),
                         "observed_sd":round(st.stdev(empirical),6)})
print(json.dumps({"python":sys.version.split()[0],"numpy":np.__version__,"seed":SEED,
                  "experiments":len(rows)*REPS,"independent_scalar_checks":scalar_checks,
                  "results":rows},indent=2))

```
