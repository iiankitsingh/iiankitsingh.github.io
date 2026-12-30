# Cost-sensitive classification thresholds with scikit-learn

Independent reproducibility study | December 30, 2026. Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0.

A classifier can rank examples accurately while making expensive decisions at its default probability threshold. Synthetic binary labels have prevalence pi = 5%, 20%, or 50%; X conditional on y follows N(1.5y, 1). The true posterior is sigmoid(1.5x - 1.5²/2 + log(pi/(1-pi))). False positives cost one, false negatives cost C = 1, 5, or 20. Predict positive when posterior p >= 1/(1+C), minimizing conditional expected loss.

Forty seeded repetitions at each prevalence generate 1200 training, 400 validation and 5000 test examples separately. A logistic regression estimates probabilities. We examine analytical Bayes and half thresholds, fitted Bayes and half thresholds, and fitted validation-minimum thresholds selected over the full ROC curve. The test data is not used for threshold selection.

| Prevalence | FN cost | True Bayes | Fitted Bayes | Fitted 0.5 | Validation-tuned |
|---:|---:|---:|---:|---:|---:|
| 5% | 1 | .046940 | .047085 | .047085 | .048815 |
| 5% | 5 | .185510 | .187295 | .222605 | .195035 |
| 5% | 20 | .441310 | .443785 | .880805 | .478255 |
| 20% | 1 | .150165 | .150545 | .150545 | .153650 |
| 20% | 5 | .403335 | .405515 | .601365 | .412280 |
| 20% | 20 | .637805 | .640945 | 2.291940 | .662745 |
| 50% | 1 | .226475 | .226680 | .226680 | .231770 |
| 50% | 5 | .396205 | .397175 | .675740 | .406975 |
| 50% | 20 | .478785 | .479490 | 2.359715 | .500995 |

At prevalence 5%, FN cost 20, fitted cost-aware loss fell 49.62% compared with threshold 0.5, though FPR rose from 0.34% to 22.90%, and FNR declined from 88.48% to 22.79%. ROC AUC matched exactly in all 120 splits, illustrating that a ranking metric does not resolve a threshold choice. Tested 9,000,000 decisions over 600,000 separately held-out observations, 1,800,000 true-Bayes equality oracle comparisons and 144,360 validation candidate comparisons. Two executions matched exactly.

## Reproduction

Execute with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.

```python
import platform
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

PREVALENCES = [.05, .20, .50]
COSTS = [1, 5, 20]
SEEDS = range(40)
DELTA = 1.5
METHODS = ("true_bayes", "true_half", "fit_bayes", "fit_half", "fit_val")

def sample(rng, n, p):
    y = rng.binomial(1, p, n)
    x = rng.normal(size=n) + DELTA * y
    return x[:, None], y

def truth(x, p):
    z = DELTA*x[:, 0] - DELTA**2/2 + np.log(p/(1-p))
    return 1/(1+np.exp(-z))

def validation_cut(y, s, c):
    fpr, tpr, t = roc_curve(y, s, drop_intermediate=False)
    k = np.bincount(y, minlength=2)
    losses = fpr*k[0] + c*(1-tpr)*k[1]
    loss = np.rint(losses).astype(int)
    np.testing.assert_allclose(losses, loss, atol=1e-8, rtol=0)
    i = np.argmin(loss)
    o = np.argsort(-s, kind="stable")
    z = y[o]
    change = np.flatnonzero(np.r_[s[o][1:] != s[o][:-1], True])
    pos = np.cumsum(z)[change]
    neg = change+1-pos
    oracle = np.r_[c*k[1], neg+c*(k[1]-pos)]
    np.testing.assert_array_equal(loss, oracle)
    np.testing.assert_array_equal(t, np.r_[np.inf, s[o][change]])
    assert (int(((s >= t[i]) & (y == 0)).sum())
            + c*int(((s < t[i]) & (y == 1)).sum())) == loss[i]
    return t[i], len(t)

def run():
    rows = {}
    candidates = decisions = pointwise = auc_checks = 0
    for p in PREVALENCES:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            xtr, ytr = sample(rng, 1200, p)
            xv, yv = sample(rng, 400, p)
            xt, yt = sample(rng, 5000, p)
            assert all(0 < y.sum() < len(y) for y in [ytr, yv, yt])
            model = LogisticRegression(C=1e6).fit(xtr, ytr)
            assert model.classes_.tolist() == [0, 1]
            sv = model.predict_proba(xv)[:, 1]
            st = model.predict_proba(xt)[:, 1]
            pt = truth(xt, p)
            assert model.coef_[0, 0] > 0
            np.testing.assert_allclose(roc_auc_score(yt, st), roc_auc_score(yt, pt), atol=1e-12, rtol=0)
            auc_checks += 1
            for c in COSTS:
                t = 1/(1+c)
                tv, k = validation_cut(yv, sv, c)
                candidates += k
                rmin = np.minimum(1-pt, c*pt)
                for m, s, cut in zip(METHODS, [pt, pt, st, st, st], [t, .5, t, .5, tv]):
                    pred = s >= cut
                    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
                    per = np.where(pred & (yt == 0), 1, np.where(~pred & (yt == 1), c, 0))
                    assert per.sum() == fp+c*fn
                    risk = np.where(pred, 1-pt, c*pt)
                    assert np.all(risk >= rmin-1e-12)
                    if m == "true_bayes":
                        np.testing.assert_allclose(risk, rmin, atol=1e-12, rtol=0)
                        pointwise += len(yt)
                    row = rows.setdefault((p, c, m), np.zeros(5))
                    row += [per.mean(), risk.mean(), fp, fn, yt.sum()]
                    decisions += len(yt)
    print(platform.python_version(), np.__version__, sklearn.__version__)
    print("validation_candidates", candidates, "test_decisions", decisions,
          "oracle_pointwise", pointwise, "auc_equal", auc_checks)
    print("prev FN_cost method empirical_cost expected_cost FPR FNR")
    total = len(SEEDS)*5000
    for (p, c, m), arr in rows.items():
        empirical, risk, fp, fn, pos = arr
        print(f"{p:.2f} {c:2d} {m:10s} {empirical/len(SEEDS):.6f} {risk/len(SEEDS):.6f} {fp/(total-pos):.4f} {fn/pos:.4f}")

run()
```

Verified output header and representative 5%/20-cost rows:

```text
3.12.16 2.3.5 1.8.0
validation_candidates 144360 test_decisions 9000000 oracle_pointwise 1800000 auc_equal 120
prev FN_cost method empirical_cost expected_cost FPR FNR
0.05 20 true_bayes 0.441310 0.441850 0.2371 0.2178
0.05 20 true_half  0.879140 0.888799 0.0033 0.8832
0.05 20 fit_bayes  0.443785 0.445915 0.2290 0.2279
0.05 20 fit_half   0.880805 0.890463 0.0034 0.8848
0.05 20 fit_val    0.478255 0.477618 0.1937 0.2966
```

## Limitations

Model correctly specified, costs fixed and known, no distribution shift. Validation tuning can be more favorable with miscalibrated scores, different objectives or shift. Repeated decisions share held-out observations, so they are not independent. This is a bounded independent study, not an upstream PR, implementation defect or real-world performance guarantee.
