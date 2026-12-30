# Target encoding, cross-fitting and categorical cardinality

Independent synthetic study, December 2026. Reproduces a known training-label leakage mechanism and extends the comparison across cardinality, stable category signal, unseen categories and regularization. No scikit-learn implementation defect is claimed; the encoder below is an independent NumPy implementation.

## Design

For each cardinality K (20, 300, 3,000) and category signal standard deviation (0 or 1), simulate 160 independent training/holdout pairs. Training has 1,500 rows, holdout has 2,500 rows, categories are uniform on K, and outcomes are a persistent category effect plus independent Gaussian error of variance one. The null regime has no category effect. Use the same data for smoothing weights m=0,5,50.

For category c, encode by (sum of training labels in c + m × training global mean)/(category count + m). For an unseen category use the available fitting subset's global mean. Compare naive full-training mapping applied back to its own training rows against five-fold cross-fitting (each training row encoded using only the other four folds, including the prior mean). Fit a one-feature OLS regression on each training representation; both methods use the full-training map on the independent holdout. A training global-mean baseline is included. No holdout labels enter encoding or fitting.

## Results

| Signal SD | K | Smoothing | Unseen holdout fraction | Direct train R² | Cross-fit train R² | Direct holdout MSE | Cross-fit holdout MSE | Baseline holdout MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20 | 0 | 0.00000 | 0.012749 | 0.001290 | 1.013564 | 1.001790 | 1.000829 |
| 0 | 20 | 5 | 0.00000 | 0.012748 | 0.001302 | 1.013546 | 1.001827 | 1.000829 |
| 0 | 20 | 50 | 0.00000 | 0.012727 | 0.001407 | 1.013434 | 1.002052 | 1.000829 |
| 0 | 300 | 0 | 0.00696 | 0.198354 | 0.001247 | 1.253156 | 1.000351 | 0.999305 |
| 0 | 300 | 5 | 0.00696 | 0.187219 | 0.001311 | 1.180916 | 1.000783 | 0.999305 |
| 0 | 300 | 50 | 0.00696 | 0.171346 | 0.001623 | 1.144921 | 1.001189 | 0.999305 |
| 0 | 3000 | 0 | 0.60479 | 0.787700 | 0.001332 | 1.346322 | 1.000000 | 0.998454 |
| 0 | 3000 | 5 | 0.60479 | 0.722869 | 0.001425 | 1.264921 | 1.000204 | 0.998454 |
| 0 | 3000 | 50 | 0.60479 | 0.676693 | 0.002424 | 1.230456 | 0.999767 | 0.998454 |
| 1 | 20 | 0 | 0.00000 | 0.477754 | 0.461983 | 1.014327 | 1.014170 | 1.933695 |
| 1 | 20 | 5 | 0.00000 | 0.477735 | 0.461898 | 1.014384 | 1.014410 | 1.933695 |
| 1 | 20 | 50 | 0.00000 | 0.476962 | 0.459991 | 1.015991 | 1.024647 | 1.933695 |
| 1 | 300 | 0 | 0.00704 | 0.597050 | 0.366723 | 1.262157 | 1.215609 | 2.014380 |
| 1 | 300 | 5 | 0.00704 | 0.574347 | 0.362846 | 1.228714 | 1.221351 | 2.014380 |
| 1 | 300 | 50 | 0.00704 | 0.533708 | 0.317534 | 1.273129 | 1.278354 | 2.014380 |
| 1 | 3000 | 0 | 0.60620 | 0.892150 | 0.084918 | 1.950167 | 1.792742 | 2.001505 |
| 1 | 3000 | 5 | 0.60620 | 0.805041 | 0.081307 | 1.862219 | 1.793257 | 2.001505 |
| 1 | 3000 | 50 | 0.60620 | 0.745315 | 0.037554 | 1.845624 | 1.853461 | 2.001505 |

At K=3,000 with no true category signal and no smoothing, direct encoding achieved training R²=0.7877, yet holdout MSE was 1.346322 versus 0.998454 for the mean-only baseline. Cross-fitting nearly eliminated false training signal (R²=0.001332), bringing MSE back to 1.000000. Even m=50 left apparent training R² 0.676693 for direct encoding in this setup: smoothing alone was not a substitute for cross-fitting.

With stable category signal at K=3,000 and m=0, cross-fitted holdout MSE was 1.792742 vs direct 1.950167 and baseline 2.001505. About 60.62% of holdout rows belonged to categories unseen in training, limiting available signal. For m=50 in that regime, cross-fitted holdout MSE 1.853461 was slightly worse than direct 1.845624, demonstrating that cross-fitting is not a universal numerical improvement under every smoothing choice. Hyperparameter selection must be done inside a separate validation design, not on this holdout.

## Verification and limits

Two executions produced identical text with Python 3.12.16 and NumPy 2.3.5. Each used 960 independent train-test pairs, 2,880 smoothing configurations and 1,007,880 explicit numerical/invariance checks. On selected folds, scalar means computed from only the fitting rows agreed with the vectorized implementation. Perturbing the excluded fold's labels by 1,000 left its mapping unchanged; unseen-category fallback was checked. Train R² is descriptive fit, not an unbiased performance estimate even with cross-fitted features. The study assumes stable effects, IID rows and a uniform category distribution, and does not address temporal or group leakage, nonuniform category frequencies, compound keys or production models. Implementation and results are independent of the official example.

Background: [scikit-learn's target encoder cross-fitting example](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html), [TargetEncoder API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html).

## Reproduce

Save as `study.py` and run twice with the stated versions.

```python
import numpy as np, sys
rng=np.random.default_rng(20261231)
R,N,M=160,1500,2500
checks=0
def enc(c,y,K,sm):
    prior=y.mean();count=np.bincount(c,minlength=K);total=np.bincount(c,weights=y,minlength=K)
    return np.divide(total+sm*prior,count+sm,out=np.full(K,prior),where=(count+sm)>0)
def fit_pred(a,y,b):
    ac=a-a.mean()
    var=ac@ac
    slope=ac@(y-y.mean())/var if var>1e-14 else 0.
    f=lambda z:y.mean()+slope*(z-a.mean())
    return f(a),f(b)
for signal in (0.,1.):
 for K in (20,300,3000):
    vals={s:[] for s in (0.,5.,50.)}
    unseen=[]
    for r in range(R):
        mu=rng.normal(0,signal,K)
        c=rng.integers(0,K,N);q=rng.integers(0,K,M)
        y=mu[c]+rng.normal(size=N);v=mu[q]+rng.normal(size=M)
        folds=np.arange(N)%5;rng.shuffle(folds)
        unseen.append((np.bincount(c,minlength=K)[q]==0).mean())
        for sm in vals:
            full=enc(c,y,K,sm)
            direct=full[c];test=full[q]
            oof=np.empty(N)
            for k in range(5):
                tr=folds!=k;ho=~tr
                mapping=enc(c[tr],y[tr],K,sm)
                oof[ho]=mapping[c[ho]]
                # independently verify an encoded row using actual included labels
                if r<10:
                    for i in np.flatnonzero(ho)[:10]:
                        same=tr&(c==c[i]);num=same.sum();prior=y[tr].mean()
                        ref=(y[same].sum()+sm*prior)/(num+sm) if num+sm>0 else prior
                        np.testing.assert_allclose(oof[i],ref,atol=1e-12,rtol=1e-12)
                        checks+=1
                    changed=y.copy();changed[ho]+=1000.
                    np.testing.assert_array_equal(enc(c[tr],changed[tr],K,sm),mapping)
                    checks+=K
            assert np.allclose(full[np.bincount(c,minlength=K)==0],y.mean())
            checks+=1
            da,db=fit_pred(direct,y,test);oa,ob=fit_pred(oof,y,test)
            trainvar=np.mean((y-y.mean())**2)
            vals[sm].append([1-np.mean((da-y)**2)/trainvar,1-np.mean((oa-y)**2)/trainvar,np.mean((db-v)**2),np.mean((ob-v)**2),np.mean((v-y.mean())**2)])
    for sm,rows in vals.items():
        nums=np.mean(rows,axis=0)
        print('| %.0f | %d | %.0f | %.5f | %s |' %(signal,K,sm,np.mean(unseen),' | '.join(f'{z:.6f}' for z in nums)))
print('Python',sys.version.split()[0],'NumPy',np.__version__,'independent train-test pairs',2*3*R,'smoothing configurations',2*3*R*3,'numeric checks',checks)

```
