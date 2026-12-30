# Feature-selection bias in repeated stratified cross-validation

**Scope:** Independent synthetic ML evaluation experiment, not a scikit-learn defect or upstream contribution. Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.0.

## Design

Balanced binary labels and independent Gaussian features. Null: no signal; signal control: first ten features differ in class-conditional means by 0.5. Feature dimensions 100, 1000, 5000. 120 development samples and 400 independently generated holdout samples. 24 seeds per configuration, five stratified folds repeated twice. Select ten features by ANOVA F statistic and fit logistic regression with identical settings. Invalid comparison selects on all development labels before folds; honest CV fits selection inside each fold. Separate final pipeline on development set only, tested on independent holdout.

## Results

| Signal difference | Features | Leaked CV accuracy | Honest CV accuracy | Holdout accuracy | Inflation (pp) |
|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 67.48% | 50.23% | 50.46% | 17.26 |
| 0 | 1000 | 76.41% | 52.29% | 49.76% | 24.12 |
| 0 | 5000 | 80.66% | 51.28% | 49.34% | 29.38 |
| 0.5 | 100 | 76.22% | 67.57% | 71.97% | 8.65 |
| 0.5 | 1000 | 79.90% | 61.27% | 63.98% | 18.63 |
| 0.5 | 5000 | 81.39% | 56.30% | 58.38% | 25.09 |

For p=5000 null, AUC 0.894502 leaked vs 0.524537 honest and 0.495976 holdout. Paired inflation 29.375 pp accuracy (MC SE 0.880 pp) and 36.997 pp AUC (MC SE 1.045 pp). With actual signal, honest fold selection recovered an average of 6.529/10 informative features at p=100 vs 1.938/10 at p=5000, and leaked estimates conceal reduced performance.

144 independently generated dev/holdout pairs, 1,440 paired folds, 144 external evaluations, 9,216 structural/reference checks. Independent ANOVA oracle and manual logistic fit validated pipeline; repeated runs byte-identical.

Repeated CV cannot repair supervised preprocessing fitted before folds. Place feature selection inside the validation pipeline. An independent holdout verifies final procedure. Synthetic balanced Gaussian classes, one logistic configuration, fixed sample sizes and no tuning; no generalization of exact inflation to production. MC uncertainty computed between independent dataset pairs, not across overlapping repeated folds. Holdout training uses 120 samples vs 96 in each CV fold, so honest estimates need not equal holdout.

Primary sources: [scikit-learn common pitfalls](https://scikit-learn.org/1.8/common_pitfalls.html), [RepeatedStratifiedKFold](https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.RepeatedStratifiedKFold.html), [f_classif](https://scikit-learn.org/1.8/modules/generated/sklearn.feature_selection.f_classif.html).

## Reproduce

Save as audit.py; run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit.py.

```python
import platform
import numpy as np
import scipy
import sklearn
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score

SEEDS = range(20261230, 20261254)
DIMS = (100, 1000, 5000)
DELTAS = (0., .5)
N_DEV = 120
N_TEST = 400
K = 10
N_SPLITS = 5
N_REPEATS = 2

def data(rng, n, p, delta):
    y = rng.permutation(np.repeat([0, 1], n//2))
    x = rng.standard_normal((n, p))
    x[:, :K] += (2*y[:, None]-1)*delta/2
    return x, y

def model():
    return LogisticRegression(C=1., solver="lbfgs", max_iter=500,
                              tol=1e-8)

def pipeline():
    return make_pipeline(SelectKBest(f_classif, k=K), model())

def oracle_scores(x, y):
    a, b = x[y==0], x[y==1]
    grand = x.mean(axis=0)
    between = len(a)*(a.mean(axis=0)-grand)**2 + len(b)*(b.mean(axis=0)-grand)**2
    within = ((a-a.mean(axis=0))**2).sum(axis=0) + ((b-b.mean(axis=0))**2).sum(axis=0)
    return between/(within/(len(x)-2))

def check_selector(sel, x, y):
    f = oracle_scores(x, y)
    np.testing.assert_allclose(sel.scores_, f, rtol=1e-8, atol=1e-12)
    np.testing.assert_array_equal(sel.get_support(indices=True),
                                  np.sort(np.argsort(f)[-K:]))

def evaluate(est, x, y):
    return accuracy_score(y, est.predict(x)), roc_auc_score(y, est.decision_function(x))

def run():
    print("python", platform.python_version(), "numpy", np.__version__,
          "scipy", scipy.__version__, "sklearn", sklearn.__version__)
    print("n_dev", N_DEV, "n_test", N_TEST, "k", K, "seeds", len(SEEDS),
          "folds", N_SPLITS*N_REPEATS)
    checks = 0
    folds = 0
    heldout = 0
    print("delta,p,leaked_acc,honest_acc,test_acc,acc_bias_pp,acc_bias_mcse_pp,"
          "leaked_auc,honest_auc,test_auc,auc_bias_pp,auc_bias_mcse_pp,"
          "honest_selected_signal,full_selected_signal")
    for delta in DELTAS:
        for p in DIMS:
            records = []
            for seed in SEEDS:
                d, h = np.random.SeedSequence([seed,p,int(delta*10)]).spawn(2)
                x, y = data(np.random.default_rng(d), N_DEV, p, delta)
                xt, yt = data(np.random.default_rng(h), N_TEST, p, delta)
                full = SelectKBest(f_classif,k=K).fit(x,y)
                check_selector(full,x,y)
                checks += 2
                zl = full.transform(x)
                rows = []
                cv=RepeatedStratifiedKFold(n_splits=N_SPLITS,
                    n_repeats=N_REPEATS, random_state=seed)
                for tr, va in cv.split(x,y):
                    assert len(np.intersect1d(tr,va))==0
                    assert len(tr)+len(va)==len(y)
                    assert y[va].sum()*2==len(va)
                    leaked = model().fit(zl[tr],y[tr])
                    honest = pipeline().fit(x[tr],y[tr])
                    sel = honest.named_steps["selectkbest"]
                    check_selector(sel,x[tr],y[tr])
                    checks += 5
                    manual = model().fit(sel.transform(x[tr]),y[tr])
                    np.testing.assert_allclose(manual.decision_function(sel.transform(x[va])),
                                              honest.decision_function(x[va]),
                                              atol=1e-12, rtol=1e-12)
                    checks += 1
                    ma, mu=evaluate(leaked,zl[va],y[va])
                    ha, hu=evaluate(honest,x[va],y[va])
                    rows.append((ma,ha,mu,hu,np.sum(sel.get_support(indices=True)<K)))
                    folds += 1
                final = pipeline().fit(x,y)
                np.testing.assert_array_equal(final.named_steps["selectkbest"].get_support(),
                                              full.get_support())
                direct=model().fit(zl,y)
                np.testing.assert_allclose(final.decision_function(xt),
                    direct.decision_function(full.transform(xt)),atol=1e-12,rtol=1e-12)
                checks += 2
                ta, tu = evaluate(final,xt,yt)
                heldout += 1
                a,b,c,e,signals = np.mean(rows,axis=0)
                records.append((a,b,ta,c,e,tu,signals,np.sum(full.get_support(indices=True)<K)))
            result=np.array(records)
            m=result.mean(axis=0)
            bacc=100*(result[:,0]-result[:,1])
            bauc=100*(result[:,3]-result[:,4])
            print(f"{delta:.1f},{p},{m[0]:.6f},{m[1]:.6f},{m[2]:.6f},"
                  f"{bacc.mean():.3f},{bacc.std(ddof=1)/np.sqrt(len(SEEDS)):.3f},"
                  f"{m[3]:.6f},{m[4]:.6f},{m[5]:.6f},"
                  f"{bauc.mean():.3f},{bauc.std(ddof=1)/np.sqrt(len(SEEDS)):.3f},"
                  f"{m[6]:.3f},{m[7]:.3f}")
    print("paired folds", folds, "independent holdouts",heldout,
          "structural/reference checks", checks)

if __name__=="__main__":
    run()
```

Actual output, identical across two runs (last two columns count first ten features; only genuine signal when delta>0):

```text
python 3.12.16 numpy 2.3.5 scipy 1.17.0 sklearn 1.8.0
n_dev 120 n_test 400 k 10 seeds 24 folds 10
delta,p,leaked_acc,honest_acc,test_acc,acc_bias_pp,acc_bias_mcse_pp,leaked_auc,honest_auc,test_auc,auc_bias_pp,auc_bias_mcse_pp,honest_selected_signal,full_selected_signal
0.0,100,0.674826,0.502257,0.504583,17.257,0.870,0.740162,0.509578,0.505753,23.058,0.952,0.917,0.875
0.0,1000,0.764063,0.522917,0.497604,24.115,0.834,0.845544,0.527749,0.498601,31.780,1.186,0.108,0.125
0.0,5000,0.806597,0.512847,0.493437,29.375,0.880,0.894502,0.524537,0.495976,36.997,1.045,0.013,0.042
0.5,100,0.762153,0.675694,0.719687,8.646,0.544,0.844792,0.746036,0.792895,9.876,0.771,6.529,7.250
0.5,1000,0.798958,0.612674,0.639792,18.628,0.996,0.887703,0.657581,0.692124,23.012,1.285,3.588,4.500
0.5,5000,0.813889,0.563021,0.583750,25.087,0.824,0.898843,0.583160,0.617202,31.568,1.153,1.938,2.750
paired folds 1440 independent holdouts 144 structural/reference checks 9216
```
