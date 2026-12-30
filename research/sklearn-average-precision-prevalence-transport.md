# Average precision under prevalence transport: a controlled scikit-learn experiment

**Scope:** Independent reproducible numerical study, not an upstream pull request, new discovery, or library-bug report. All examples are synthetic. Evaluation on scikit-learn 1.8.0, NumPy 2.3.5 and SciPy 1.17.0.

## Research question

When a classifier's class-conditional score distributions remain fixed but the fraction of positive examples changes, how much does average precision (AP) change, and what happens to ROC AUC? Can estimates for a target prevalence be obtained from a balanced validation set?

The prediction scores are abstract ranking scores, not calibrated probabilities. We generated independent samples of 4,000 normal scores per class for 12 seeded replicates. Negative-class scores follow N(0,1); the positive class follows N(delta,1), with delta = 0, 1, or 2. For each seed, each separation and either continuous or integer-rounded scores, we held the score/label pairs fixed and evaluated seven target prevalences from 1% to 95% using class-constant sample weights. This produces 504 weighted evaluations. Rounded scores deliberately introduce ties; the sample is not repeatedly resampled for each prevalence.

## Independent reference calculation

Let pi be target prevalence, T(t) = P(score ≥ t | positive), and F(t) = P(score ≥ t | negative). Then the precision at threshold t is

    precision(t; pi) = pi*T(t) / (pi*T(t) + (1-pi)*F(t)).

For a finite sample, T and F come from independent counts at each unique score, processing all tied scores together. AP is the sum of precision multiplied by the positive-class probability mass at each threshold. The independent ROC-AUC oracle counts the fraction of positive–negative score pairs where the positive score is larger, giving half credit for ties. The API sample weights are pi/n_positive and (1-pi)/n_negative. No classifier retraining is involved. This preserves each empirical conditional distribution exactly.

For continuous Gaussian scores, T(t) = Phi(delta-t), F(t) = Phi(-t); a separate population calculation integrates precision(t;pi) against the positive-class normal density. ROC AUC is Phi(delta/sqrt(2)). Quadrature was checked by replaying a narrower integration interval and a different tolerance.

## Results

Mean empirical AP for continuous scores (SD across seeds in the replay output):

| Target prevalence | delta=0, no signal | delta=1 | delta=2 |
|---:|---:|---:|---:|
| 1% | 0.010216 | 0.047312 | 0.283089 |
| 5% | 0.049999 | 0.174434 | 0.537081 |
| 10% | 0.099738 | 0.291379 | 0.663359 |
| 20% | 0.199265 | 0.459087 | 0.784610 |
| 50% | 0.498441 | 0.750893 | 0.921101 |
| 80% | 0.798846 | 0.919033 | 0.976991 |
| 95% | 0.949636 | 0.981401 | 0.994909 |
| Mean ROC AUC (unchanged across prevalences) | 0.499238 | 0.759622 | 0.920957 |

For delta=1, AP dropped from 0.750893 to 0.047312 when prevalence fell from 50% to 1%, while ROC AUC remained 0.759622. The independent Gaussian population APs at those prevalences were 0.752996 and 0.042208. With integer rounding, mean APs were 0.696412 and 0.031872 respectively, and ROC AUC was 0.742049. Rounding changes the ranking by introducing ties; changing prevalence alone does not.

Weighted scikit-learn calculations agreed with the finite-sample oracle on every fixture. Maximum absolute deviations: AP 2.25e-14, ROC AUC 5.36e-14 and precision 2.15e-14 (rounded upward). All 4,037,740 precision/recall coordinate comparisons matched within the configured tolerance. Across each of 72 seed/separation/rounding combinations, AP was nondecreasing and the range of ROC AUC across all seven prevalences was below 1e-11. Additional tests:

- 14 explicit integer-multiplicity replications verified weighted vs literally replicated unweighted AP and AUC.
- Seven constant-score controls verified AP = target prevalence and ROC AUC = 0.5.
- Seven jointly permuted and strictly increasing score transformation controls verified ranking-metric invariance.

The output was rerun and verified byte-identical.

## Practical implication and limits

Do not interpret AP deterioration across populations as an automatic classifier-performance regression. Compare models on a common target prevalence or report a prevalence-sensitivity curve, along with ROC AUC and class prevalence. This weighting estimates a hypothetical target under the label-shift assumption (unchanged class-conditional score distributions), not under arbitrary domain shift. A sample with no observations in a class cannot estimate that class's curve. Variation reported here is sample standard deviation over 12 independently seeded fixtures, not a confidence interval or a claim of real-world generalization. Rare high-score tails can have visibly larger finite-sample error at low prevalence. Quantization and ties change rankings, and thresholds chosen for operational cost or probability calibration would require separate evaluation. AP is the step-weighted precision summary, not trapezoidal PR area. Neither model calibration nor performance on real deployment records was evaluated.

## Reproduce

Save the following code as audit.py in an empty working directory. It requires only the three named libraries and uses no external data or network calls when run.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit.py

SHA-256 of audit.py: 7933aa094415ca9e4fff76737a1a5bf13ad52ba43dc7f33cbb3c217ca15570f6.

```python
#!/usr/bin/env python3
"""Reproduce prevalence-transport comparisons, with independent count oracles."""
import numpy as np
import scipy
import sklearn
from scipy.integrate import quad
from scipy.special import ndtr
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

PREVALENCES = np.array([.01, .05, .10, .20, .50, .80, .95])
DELTAS = (0., 1., 2.)
SEEDS = range(20261230, 20261242)
N_PER_CLASS = 4000

def count_oracle(y, score):
    # Empirical probability masses at each distinct score, sorted high to low.
    thresholds, bins = np.unique(score, return_inverse=True)
    p = np.bincount(bins[y == 1], minlength=len(thresholds))[::-1]
    n = np.bincount(bins[y == 0], minlength=len(thresholds))[::-1]
    tpr = np.cumsum(p) / p.sum()
    fpr = np.cumsum(n) / n.sum()
    # Pairwise ranking probability: positive wins against lower negative
    # scores and receives half credit for ties.
    auc = np.dot(p, n.sum() - np.cumsum(n) + .5 * n) / (p.sum() * n.sum())
    return thresholds, p / p.sum(), tpr, fpr, auc

def weighted_metrics(y, score, pi, oracle):
    thresholds, masses, tpr, fpr, auc = oracle
    p = np.divide(pi*tpr, pi*tpr + (1-pi)*fpr)
    ap = np.dot(masses, p)
    w = np.where(y == 1, pi / (y == 1).sum(), (1-pi) / (y == 0).sum())
    p_sk, r_sk, ts_sk = precision_recall_curve(y, score, sample_weight=w)
    np.testing.assert_array_equal(ts_sk, thresholds)
    np.testing.assert_allclose(p_sk, np.r_[p[::-1], 1.], atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(r_sk, np.r_[tpr[::-1], 0.], atol=1e-11, rtol=1e-10)
    ap_sk = average_precision_score(y, score, sample_weight=w)
    auc_sk = roc_auc_score(y, score, sample_weight=w)
    np.testing.assert_allclose(ap_sk, ap, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(auc_sk, auc, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(w[y == 1].sum() / w.sum(), pi, atol=1e-14)
    return ap_sk, auc_sk, abs(ap_sk-ap), abs(auc_sk-auc), np.abs(p_sk - np.r_[p[::-1], 1.]).max()

def population_ap(pi,delta):
    # From S|Y=1 ~ N(delta,1), S|Y=0 ~ N(0,1):
    # integrate precision(s) over the conditional density of positive scores.
    def integrand(z):
        tpr, fpr = ndtr(-z), ndtr(-z-delta)
        return pi*tpr/(pi*tpr+(1-pi)*fpr)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    result, err = quad(integrand, -12., 12., epsabs=1e-12, epsrel=1e-12)
    alt, _ = quad(integrand, -10., 10., epsabs=1e-10, epsrel=1e-10)
    np.testing.assert_allclose(result,alt,atol=1e-10,rtol=1e-9)
    assert err < 1e-9
    return result

def main():
    print('Versions', sklearn.__version__, np.__version__, scipy.__version__)
    records, max_tol = [], np.zeros(3)
    curve_checks = 0
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        y = np.r_[np.ones(N_PER_CLASS,dtype=int), np.zeros(N_PER_CLASS,dtype=int)]
        pos, neg = rng.normal(size=(2,N_PER_CLASS))
        for delta in DELTAS:
            s = np.r_[pos+delta, neg]
            for rounded in (False,True):
                score = np.round(s,0) if rounded else s
                oracle = count_oracle(y,score)
                current = []
                for pi in PREVALENCES:
                    ap,auc,*errs = weighted_metrics(y,score,pi,oracle)
                    max_tol = np.maximum(max_tol,errs)
                    curve_checks += 2 * (oracle[0].size + 1)
                    current.append([ap,auc])
                    records.append((seed,delta,rounded,pi,ap,auc))
                current = np.array(current)
                assert np.all(np.diff(current[:,0]) >= -1e-12)
                assert np.ptp(current[:,1]) < 1e-11
    print('Weighted fixture count',len(records),'curve point checks',curve_checks)
    print('Max discrepancies AP, AUC, precision',max_tol.tolist())
    for delta in DELTAS:
        print(f'\nDelta={delta:g}; Gaussian population ROC-AUC={ndtr(delta/np.sqrt(2)):.6f}')
        for rounded in (False,True):
            print('rounded' if rounded else 'continuous')
            for pi in PREVALENCES:
                a = np.array([(r[4],r[5]) for r in records if r[1]==delta and r[2]==rounded and r[3]==pi])
                mean = a.mean(axis=0)
                sd = a.std(axis=0,ddof=1)
                pop = population_ap(pi, delta) if not rounded else np.nan
                print(f'{pi:.2f} AP={mean[0]:.6f} SD={sd[0]:.6f} AUC={mean[1]:.6f} pop_AP={pop:.6f}')
    # Exact finite-sample verification with explicit integer multiplicities.
    # This checks weighted metrics against unweighted metrics rather than
    # relying exclusively on the weighted ranking formulas.
    y = np.repeat([1,0], 100)
    score = np.round(np.random.default_rng(2718).normal(size=200)+y)
    for pos_rep, neg_rep in ((1,99),(1,19),(1,9),(1,4),(1,1),(4,1),(19,1)):
        reps = np.where(y==1,pos_rep,neg_rep)
        for metric in (average_precision_score,roc_auc_score):
            np.testing.assert_allclose(metric(y,score,sample_weight=reps),
                                       metric(np.repeat(y,reps),np.repeat(score,reps)),
                                       atol=1e-12,rtol=1e-12)
    print('14 integer-weight replication comparisons passed')
    # Constant-score classifier: AP equals prevalence, ROC-AUC equals 0.5.
    score = np.ones_like(y)
    for pi in PREVALENCES:
        ap,auc,*_ = weighted_metrics(y,score,pi,count_oracle(y,score))
        np.testing.assert_allclose([ap,auc],[pi,.5],atol=1e-12)
    print('7 constant-score controls passed')
    # Permutation invariance and score ordering check with a fixed increasing transform.
    rng=np.random.default_rng(33); score=rng.normal(size=200); order=rng.permutation(200)
    for pi in PREVALENCES:
        a,b,*_=weighted_metrics(y,score,pi,count_oracle(y,score))
        s=score[order] * 7.0 + 3.0
        c,d,*_=weighted_metrics(y[order],s,pi,count_oracle(y[order],s))
        np.testing.assert_allclose([a,b],[c,d],atol=1e-12,rtol=1e-12)
    print('7 permutation/monotone-transform controls passed')
if __name__=='__main__':
    main()
```

### Recorded output (one run)

```text
Versions 1.8.0 2.3.5 1.17.0
Weighted fixture count 504 curve point checks 4037740
Max discrepancies AP, AUC, precision [2.2426505097428162e-14, 5.3512749786932545e-14, 2.142730437526552e-14]

Delta=0; Gaussian population ROC-AUC=0.500000
continuous
0.01 AP=0.010216 SD=0.000304 AUC=0.499238 pop_AP=0.010000
0.05 AP=0.049999 SD=0.000768 AUC=0.499238 pop_AP=0.050000
0.10 AP=0.099738 SD=0.001405 AUC=0.499238 pop_AP=0.100000
0.20 AP=0.199265 SD=0.002494 AUC=0.499238 pop_AP=0.200000
0.50 AP=0.498441 SD=0.003973 AUC=0.499238 pop_AP=0.500000
0.80 AP=0.798846 SD=0.002601 AUC=0.499238 pop_AP=0.800000
0.95 AP=0.949636 SD=0.000783 AUC=0.499238 pop_AP=0.950000
rounded
0.01 AP=0.010007 SD=0.000088 AUC=0.499013 pop_AP=nan
0.05 AP=0.049874 SD=0.000509 AUC=0.499013 pop_AP=nan
0.10 AP=0.099720 SD=0.001019 AUC=0.499013 pop_AP=nan
0.20 AP=0.199455 SD=0.001867 AUC=0.499013 pop_AP=nan
0.50 AP=0.499047 SD=0.002990 AUC=0.499013 pop_AP=nan
0.80 AP=0.799338 SD=0.001937 AUC=0.499013 pop_AP=nan
0.95 AP=0.949796 SD=0.000578 AUC=0.499013 pop_AP=nan

Delta=1; Gaussian population ROC-AUC=0.760250
continuous
0.01 AP=0.047312 SD=0.006439 AUC=0.759622 pop_AP=0.042208
0.05 AP=0.174434 SD=0.009687 AUC=0.759622 pop_AP=0.173315
0.10 AP=0.291379 SD=0.010376 AUC=0.759622 pop_AP=0.292836
0.20 AP=0.459087 SD=0.009443 AUC=0.759622 pop_AP=0.462121
0.50 AP=0.750893 SD=0.005267 AUC=0.759622 pop_AP=0.752996
0.80 AP=0.919033 SD=0.001882 AUC=0.759622 pop_AP=0.919729
0.95 AP=0.981401 SD=0.000447 AUC=0.759622 pop_AP=0.981558
rounded
0.01 AP=0.031872 SD=0.003037 AUC=0.742049 pop_AP=nan
0.05 AP=0.131948 SD=0.004567 AUC=0.742049 pop_AP=nan
0.10 AP=0.232539 SD=0.005564 AUC=0.742049 pop_AP=nan
0.20 AP=0.388985 SD=0.006045 AUC=0.742049 pop_AP=nan
0.50 AP=0.696412 SD=0.004438 AUC=0.742049 pop_AP=nan
0.80 AP=0.896597 SD=0.001814 AUC=0.742049 pop_AP=nan
0.95 AP=0.975812 SD=0.000451 AUC=0.742049 pop_AP=nan

Delta=2; Gaussian population ROC-AUC=0.921350
continuous
0.01 AP=0.283089 SD=0.034478 AUC=0.920957 pop_AP=0.269020
0.05 AP=0.537081 SD=0.021153 AUC=0.920957 pop_AP=0.537564
0.10 AP=0.663359 SD=0.014497 AUC=0.920957 pop_AP=0.665471
0.20 AP=0.784610 SD=0.008767 AUC=0.920957 pop_AP=0.786469
0.50 AP=0.921101 SD=0.003051 AUC=0.920957 pop_AP=0.921768
0.80 AP=0.976991 SD=0.000875 AUC=0.920957 pop_AP=0.977166
0.95 AP=0.994909 SD=0.000193 AUC=0.920957 pop_AP=0.994946
rounded
0.01 AP=0.178856 SD=0.019152 AUC=0.903858 pop_AP=nan
0.05 AP=0.407828 SD=0.013741 AUC=0.903858 pop_AP=nan
0.10 AP=0.540907 SD=0.010366 AUC=0.903858 pop_AP=nan
0.20 AP=0.684606 SD=0.007346 AUC=0.903858 pop_AP=nan
0.50 AP=0.872308 SD=0.003286 AUC=0.903858 pop_AP=nan
0.80 AP=0.960803 SD=0.001062 AUC=0.903858 pop_AP=nan
0.95 AP=0.991166 SD=0.000243 AUC=0.903858 pop_AP=nan
14 integer-weight replication comparisons passed
7 constant-score controls passed
7 permutation/monotone-transform controls passed
```

## Primary documentation

- [scikit-learn 1.8: average_precision_score](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.average_precision_score.html)
- [scikit-learn 1.8: precision_recall_curve](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.precision_recall_curve.html)
- [scikit-learn 1.8: roc_auc_score](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.roc_auc_score.html)
