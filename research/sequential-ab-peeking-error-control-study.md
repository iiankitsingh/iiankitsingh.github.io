# Sequential A/B test peeking: error control and sample-size trade-offs

An independent synthetic reproducibility study (December 2026). This is not a report on an upstream defect, clinical trial, or real customer experiment.

## Design

Two Gaussian arms with known unit variance, maximum 200 independent observations per arm. Effects are 0, 0.15, and 0.30 standard deviations. Each path represents independent blocks of 10 per arm; cumulative Z statistics therefore share earlier data. The 1, 5, 10, or 20 planned looks are equally spaced. For each effect, 100,000 paths are shared across policies to make comparisons paired. All tests are two-sided, with nominal family-wise alpha = 0.05.

- Last-only: test once at the final sample size.
- Unadjusted: reject on the first p-value ≤ 0.05; not an error-controlled sequential design.
- Equal split: per-look alpha = 0.05 / K.
- Late-weighted split: per-look alpha at look j = 0.05 × 2j/[K(K+1)].

Both split policies control the probability of any false rejection by the union bound regardless of dependence when individual null p-values are valid and the looks are prespecified. They may be conservative. Sampling stops after the first rejection or at the maximum. Rejection rate under the null measures Type I error; under each alternative it measures power.

## Results

| Standardized effect | Looks | Policy | Rejection rate | Mean observations per arm |
|---:|---:|---|---:|---:|
| 0.00 | 1 | last only | 5.049% | 200.00 |
| 0.00 | 1 | unadjusted | 5.049% | 200.00 |
| 0.00 | 1 | equal split | 5.049% | 200.00 |
| 0.00 | 1 | late-weighted split | 5.049% | 200.00 |
| 0.00 | 5 | last only | 5.049% | 200.00 |
| 0.00 | 5 | unadjusted | 14.257% | 185.24 |
| 0.00 | 5 | equal split | 3.267% | 196.79 |
| 0.00 | 5 | late-weighted split | 3.148% | 197.92 |
| 0.00 | 10 | last only | 5.049% | 200.00 |
| 0.00 | 10 | unadjusted | 19.498% | 175.98 |
| 0.00 | 10 | equal split | 2.610% | 196.99 |
| 0.00 | 10 | late-weighted split | 2.299% | 198.22 |
| 0.00 | 20 | last only | 5.049% | 200.00 |
| 0.00 | 20 | unadjusted | 24.944% | 165.81 |
| 0.00 | 20 | equal split | 1.912% | 197.60 |
| 0.00 | 20 | late-weighted split | 1.560% | 198.66 |
| 0.15 | 1 | last only | 32.233% | 200.00 |
| 0.15 | 1 | unadjusted | 32.233% | 200.00 |
| 0.15 | 1 | equal split | 32.233% | 200.00 |
| 0.15 | 1 | late-weighted split | 32.233% | 200.00 |
| 0.15 | 5 | last only | 32.233% | 200.00 |
| 0.15 | 5 | unadjusted | 43.289% | 161.84 |
| 0.15 | 5 | equal split | 20.069% | 185.48 |
| 0.15 | 5 | late-weighted split | 22.737% | 187.55 |
| 0.15 | 10 | last only | 32.233% | 200.00 |
| 0.15 | 10 | unadjusted | 48.151% | 149.16 |
| 0.15 | 10 | equal split | 15.988% | 187.07 |
| 0.15 | 10 | late-weighted split | 18.291% | 188.58 |
| 0.15 | 20 | last only | 32.233% | 200.00 |
| 0.15 | 20 | unadjusted | 52.544% | 137.98 |
| 0.15 | 20 | equal split | 12.324% | 189.37 |
| 0.15 | 20 | late-weighted split | 14.131% | 190.70 |
| 0.30 | 1 | last only | 84.957% | 200.00 |
| 0.30 | 1 | unadjusted | 84.957% | 200.00 |
| 0.30 | 1 | equal split | 84.957% | 200.00 |
| 0.30 | 1 | late-weighted split | 84.957% | 200.00 |
| 0.30 | 5 | last only | 84.957% | 200.00 |
| 0.30 | 5 | unadjusted | 88.873% | 108.23 |
| 0.30 | 5 | equal split | 71.522% | 143.05 |
| 0.30 | 5 | late-weighted split | 75.684% | 147.43 |
| 0.30 | 10 | last only | 84.957% | 200.00 |
| 0.30 | 10 | unadjusted | 90.279% | 92.59 |
| 0.30 | 10 | equal split | 64.972% | 144.92 |
| 0.30 | 10 | late-weighted split | 70.069% | 147.78 |
| 0.30 | 20 | last only | 84.957% | 200.00 |
| 0.30 | 20 | unadjusted | 91.419% | 81.76 |
| 0.30 | 20 | equal split | 58.197% | 150.30 |
| 0.30 | 20 | late-weighted split | 63.489% | 152.14 |

At 20 looks under the null, unadjusted monitoring rejected 24.944% of experiments compared with 5.049% for a fixed final test. Equal splitting reduced rejection to 1.912%, and late-weighted splitting to 1.560%. These are conservative approaches, not optimally calibrated sequential boundaries. At effect 0.30, the fixed test reached 84.957% power; equal and late-weighted splits reached 58.197% and 63.489%, respectively, using fewer observations on average. The unadjusted approach's higher apparent power is not a fair comparison because it fails the 5% error budget.

Monte Carlo uncertainty: each proportion uses 100,000 paths; its standard error is sqrt(p(1-p)/100000), at most 0.158 percentage points. Comparisons across policies are paired, not independent.

## Verification and limits

Two separate executions produced identical output using Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Each run used 300,000 paths and 6,000,000 Gaussian blocks. There were 6,000,000 numerical p-value comparisons using equivalent SciPy functions (not independent library implementations), 7,680 scalar decision/stop-size checks, analytical fixed-design rejection checks and null error-budget assertions. The simulation does not model unknown variances, unequal allocation, missing data, changing user populations, or arbitrary adaptive look schedules. A calibrated group-sequential or always-valid approach would need its own design and validation.

Background: [Group sequential methods and non-independent cumulative statistics](https://pmc.ncbi.nlm.nih.gov/articles/PMC12171965/); [simulation-calibrated stopping designs](https://pmc.ncbi.nlm.nih.gov/articles/PMC5345756/).

## Reproduce

Save the following as `study.py` in a clean environment with the stated versions, and run `python study.py` twice. No downloads, service calls, or external data are needed after installing dependencies.

```python
import numpy as np
from scipy.stats import norm
from scipy.special import ndtr
import scipy, sys
rng = np.random.default_rng(20261230)
R = 100_000
alpha = .05
looks = [1,5,10,20]
records=[]
check_count=0
for effect in (0., .15, .3):
    # Difference of two independent N(mu,1) sample means in each 10-per-arm block.
    blocks = rng.normal(effect*np.sqrt(10/2), 1, (R,20))
    z = np.cumsum(blocks,axis=1)/np.sqrt(np.arange(1,21))
    p = 2*norm.sf(abs(z))
    np.testing.assert_allclose(p, 2*ndtr(-abs(z)), rtol=2e-14, atol=1e-15)
    check_count += p.size
    for k in looks:
        idx=np.arange(20//k-1,20,20//k)
        pp=p[:,idx]
        cutoffs={
          'last only':np.r_[np.zeros(k-1),alpha],
          'unadjusted':np.full(k,alpha),
          'equal split':np.full(k,alpha/k),
          'late-weighted split':alpha*2*np.arange(1,k+1)/(k*(k+1))
        }
        ordinary=pp<=alpha
        naive=ordinary.any(axis=1)
        assert np.all(naive | ~ordinary[:,-1])
        for method,cut in cutoffs.items():
            hits=pp<=cut
            reject=hits.any(axis=1)
            first=np.where(reject,hits.argmax(axis=1),k-1)
            stop=(idx[first]+1)*10
            assert np.all(naive | ~reject)
            assert np.isclose(cut.sum(),alpha) or method=='unadjusted'
            # Scalar independent decision procedure on 80 rows for each case.
            for i in range(80):
                j=next((j for j in range(k) if pp[i,j]<=cut[j]),None)
                assert bool(reject[i])==(j is not None)
                assert stop[i]==(idx[j if j is not None else -1]+1)*10
                check_count+=2
            rate=reject.mean()
            if method=='last only':
                mu=effect*np.sqrt(200/2)
                q=norm.isf(alpha/2)
                analytic=norm.sf(q-mu)+norm.cdf(-q-mu)
                assert abs(rate-analytic)<6*np.sqrt(analytic*(1-analytic)/R)+1e-6
            if effect==0. and method in ('equal split','late-weighted split'):
                assert rate<=alpha+6*np.sqrt(alpha*(1-alpha)/R)
            records.append((effect,k,method,rate,stop.mean()))
print('Python',sys.version.split()[0],'NumPy',np.__version__,'SciPy',scipy.__version__)
print('path count',3*R,'normal blocks',3*R*20,'checks',check_count)
for row in records:
    print('| %.2f | %d | %s | %.3f%% | %.2f |' %(row[0],row[1],row[2],row[3]*100,row[4]))

```
