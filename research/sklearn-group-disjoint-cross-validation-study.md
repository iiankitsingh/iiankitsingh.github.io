# Cross-validation for repeated entities: row-level versus group-disjoint evaluation

Independent machine-learning reproducibility study · 2026-12-30

## Design

Synthetic y_gi = 2x_gi + u_g + ε_gi, independent standard normal x and ε; persistent entity effect u normally distributed with SD 0,1,3. 100 development entities, 25 independently generated holdout entities, 1,4,16 observations each. Ridge with covariate and one-hot encoded entity ID (fitted inside each fold), compared to covariate-only Ridge. Five-fold random row and group-disjoint evaluation plus entirely new-entity holdout.

108 datasets, 2,376 model fits, 420,960 calculation and split-integrity checks.

## Results

Mean entity model RMSE over 12 replicates:

| Repeats | Entity SD | Row CV | Group CV | New-entity holdout |
|---:|---:|---:|---:|---:|
|1|0|.973057|.972041|1.013067|
|1|1|1.444693|1.440779|1.451241|
|1|3|3.215746|3.223216|3.027350|
|4|0|1.093323|1.004675|1.013963|
|4|1|1.146211|1.367419|1.367413|
|4|3|1.438413|3.138223|3.114875|
|16|0|1.043016|1.009037|1.004724|
|16|1|1.039199|1.405401|1.393978|
|16|3|1.067366|3.249483|2.990540|

At 16 repeats and SD3, all randomly held-out rows came from previously seen entities; group CV and holdout had zero overlap. Row CV RMSE was about 64% below unseen holdout. Group CV was higher than row CV in all 12 replicates (differences 1.825041–2.521874). No-entity-effect control: row CV entity model RMSE 1.043016 versus covariate-only 1.008917.

## Reproduce

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0.

```python
import platform
from collections import defaultdict
import numpy as np
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_squared_error

N,H=100,25
rows=defaultdict(list)
checks=0
for rep in range(12):
    rng=np.random.default_rng(20261230+rep)
    for m in (1,4,16):
        for tau in (0.,1.,3.):
            group=np.repeat(np.arange(N+H),m)
            x=rng.normal(size=len(group))
            u=rng.normal(0,tau,N+H)
            y=2*x+u[group]+rng.normal(size=len(group))
            X=np.c_[x,group]
            train=np.arange(N*m)
            test=np.arange(N*m,(N+H)*m)
            assert not np.intersect1d(group[train],group[test]).size
            checks+=1

            def fit_predict(tr,va):
                global checks
                transform=ColumnTransformer([
                    ("x","passthrough",[0]),
                    ("entity",OneHotEncoder(handle_unknown="ignore"),[1])
                ])
                model=make_pipeline(transform,Ridge(alpha=1.,solver="lsqr",tol=1e-10))
                model.fit(X[tr],y[tr])
                pred=model.predict(X[va])
                base=Ridge(alpha=1.,solver="lsqr",tol=1e-10).fit(X[tr,:1],y[tr])
                pred0=base.predict(X[va,:1])
                seen=np.isin(group[va],group[tr])
                enc=transform.named_transformers_["entity"].transform(X[va,1:])
                np.testing.assert_array_equal(np.asarray(enc.sum(axis=1)).ravel(),seen.astype(int))
                checks+=len(va)
                reg=model.named_steps["ridge"]
                np.testing.assert_allclose(pred[~seen],reg.intercept_+reg.coef_[0]*X[va[~seen],0],
                                           rtol=1e-9,atol=1e-10)
                checks+=int((~seen).sum())
                return pred,pred0,seen

            for label,splitter in (("row",KFold(5,shuffle=True,random_state=rep)),
                                  ("group",GroupKFold(5))):
                p=np.empty(len(train))
                p0=np.empty(len(train))
                seen=np.zeros(len(train),bool)
                assigned=np.zeros(len(train),int)
                splits=splitter.split(X[train],y[train]) if label=="row" else splitter.split(X[train],y[train],group[train])
                for tr,va in splits:
                    assert not np.intersect1d(tr,va).size
                    checks+=1
                    p[va],p0[va],seen[va]=fit_predict(train[tr],train[va])
                    assigned[va]+=1
                assert np.all(assigned==1)
                checks+=len(train)
                if label=="group" or m==1:
                    assert not seen.any()
                    checks+=1
                rows[m,tau,label].append([mean_squared_error(y[train],p)**.5,
                                          mean_squared_error(y[train],p0)**.5,seen.mean()])
            p,p0,seen=fit_predict(train,test)
            assert not seen.any()
            checks+=1
            rows[m,tau,"holdout"].append([mean_squared_error(y[test],p)**.5,
                                          mean_squared_error(y[test],p0)**.5,seen.mean()])

print(platform.python_version(),np.__version__,scipy.__version__,sklearn.__version__)
print("repeats group_sd method entity_rmse covariate_rmse fraction_seen")
for m in (1,4,16):
    for tau in (0.,1.,3.):
        for label in ("row","group","holdout"):
            vals=np.mean(rows[m,tau,label],axis=0)
            print(m,tau,label,*[f"{v:.6f}" for v in vals])
print("scenarios",12*3*3,"model_fits",12*3*3*11*2,"checks",checks)
for m,tau in ((4,3.),(16,3.),(16,0.)):
    paired=np.asarray(rows[m,tau,"group"])[:,0]-np.asarray(rows[m,tau,"row"])[:,0]
    print("group_minus_row",m,tau,*[f"{v:.6f}" for v in (paired.mean(),paired.min(),paired.max())])
```

Observed output excerpt:

```text
3.12.16 2.3.5 1.17.0 1.8.0
repeats group_sd method entity_rmse covariate_rmse fraction_seen
16 3.0 row 1.067366 3.216305 1.000000
16 3.0 group 3.249483 3.250223 0.000000
16 3.0 holdout 2.990540 2.994122 0.000000
scenarios 108 model_fits 2376 checks 420960
group_minus_row 4 3.0 1.699810 1.496356 1.915524
group_minus_row 16 3.0 2.182118 1.825041 2.521874
group_minus_row 16 0.0 -0.033979 -0.043865 -0.026320
```

## Limitations and interpretation

The evaluation split must reflect deployment. Random row CV can be appropriate for future records of previously seen entities, but does not estimate transfer to completely new entities. Group-disjoint evaluation addresses that question. Synthetic equal groups, explicit entity ID, additive Gaussian effects, linear model/fixed regularization only. Not evidence for temporal shifts, unequal/unknown entities or arbitrary models. Group CV trains on fewer entities than final holdout model; replicate differences describe empirical variation, not confidence intervals. No upstream contribution, defect report or peer-reviewed publication claimed.
