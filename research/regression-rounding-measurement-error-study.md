# Regression under rounded measurements: correction assumptions and identifiability

Independent synthetic study, December 2026. No upstream bug or real-world result is claimed.

## Question and method

Does treating rounding as additive, independent uniform measurement noise reliably correct the slope of a linear regression? Consider X uniform on a known interval, Y = 1.5 X + independent Gaussian noise with standard deviation 0.4. Four X supports are investigated: wide [-3,3], offset [-0.4,1.4], near a rounding boundary [0.45,0.55], and within a coarse bin [-0.15,0.15]. Two step sizes h (0.25 and 1) and two observation mechanisms are compared: deterministic rounding W = h round(X/h), and independent additive uniform noise W = X + U(-h/2,h/2).

For each support, generate 500 independent datasets with 2,000 observations, sharing the latent dataset and outcome across observation mechanisms and step sizes. Compare:

- Naive ordinary least squares of Y on W.
- Classical variance subtraction: sample cov(W,Y)/(sample var(W) - h²/12), unavailable if the denominator is nonpositive or effectively zero.
- Oracle regression calibration: regress Y on E[X|W], the midpoint of the intersection of [W-h/2,W+h/2] with the known support of X. This formula applies to both observation mechanisms under the precise uniform assumptions in this study. The known distribution is additional information, not available automatically in practice.
- Latent-X oracle regression, a reference only.

The population naive slope is beta times cov(W,X)/var(W); for rounding, compute these moments by exact bin probabilities and conditional means. For independent uniform noise, the analytic attenuation factor is var(X)/(var(X)+h²/12). Neither variance subtraction nor the naive estimator is defined for constant W.

## Results

Entries for each estimator are number of finite fits out of 500, mean slope, and RMSE relative to the true slope (conditional on finite fits). Population slopes are analytical reference values for the naive estimator only; nan means W is constant.

| X support | Step h | Mechanism | Population naive | Naive (valid, mean, RMSE) | Variance subtraction | Oracle calibration | Latent-X benchmark |
|---|---:|---|---:|---|---|---|---|
| wide | 0.25 | round | 1.49611 | 500/500, 1.49595, 0.00658 | 500/500, 1.49855, 0.00540 | 500/500, 1.49984, 0.00518 | 500/500, 1.49980, 0.00504 |
| wide | 0.25 | uniform noise | 1.49740 | 500/500, 1.49720, 0.00602 | 500/500, 1.49980, 0.00535 | 500/500, 1.49980, 0.00533 | 500/500, 1.49980, 0.00504 |
| wide | 1.00 | round | 1.44079 | 500/500, 1.44076, 0.05962 | 500/500, 1.47973, 0.02148 | 500/500, 1.49989, 0.00685 | 500/500, 1.49980, 0.00504 |
| wide | 1.00 | uniform noise | 1.45946 | 500/500, 1.45928, 0.04136 | 500/500, 1.49983, 0.00754 | 500/500, 1.49982, 0.00720 | 500/500, 1.49980, 0.00504 |
| offset | 0.25 | round | 1.48269 | 500/500, 1.48155, 0.02590 | 500/500, 1.51063, 0.02141 | 500/500, 1.49884, 0.01834 | 500/500, 1.49875, 0.01761 |
| offset | 0.25 | uniform noise | 1.47161 | 500/500, 1.47024, 0.03462 | 500/500, 1.49861, 0.01813 | 500/500, 1.49866, 0.01794 | 500/500, 1.49875, 0.01761 |
| offset | 1.00 | round | 1.35000 | 500/500, 1.34893, 0.15314 | 500/500, 2.02391, 0.52526 | 500/500, 1.49881, 0.02787 | 500/500, 1.49875, 0.01761 |
| offset | 1.00 | uniform noise | 1.14623 | 500/500, 1.14574, 0.35479 | 500/500, 1.50027, 0.02902 | 500/500, 1.49886, 0.02528 | 500/500, 1.49875, 0.01761 |
| near boundary | 0.25 | round | nan | 0/500, NA, NA | 0/500, NA, NA | 0/500, NA, NA | 500/500, 1.49346, 0.31428 |
| near boundary | 0.25 | uniform noise | 0.20690 | 500/500, 0.21291, 1.29227 | 500/500, 1.57421, 0.89735 | 500/500, 1.51823, 0.71160 | 500/500, 1.49346, 0.31428 |
| near boundary | 1.00 | round | 0.07500 | 500/500, 0.07507, 1.42505 | 500/500, 0.11263, 1.38764 | 500/500, 1.50139, 0.36327 | 500/500, 1.49346, 0.31428 |
| near boundary | 1.00 | uniform noise | 0.01485 | 500/500, 0.01333, 1.48702 | 338/500, 1.59626, 8.42519 | 500/500, 1.43373, 1.34021 | 500/500, 1.49346, 0.31428 |
| within coarse bin | 0.25 | round | 0.82500 | 500/500, 0.82197, 0.68358 | 500/500, 1.65552, 0.25299 | 500/500, 1.49449, 0.15809 | 500/500, 1.49066, 0.10546 |
| within coarse bin | 0.25 | uniform noise | 0.88525 | 500/500, 0.87908, 0.62604 | 500/500, 1.49075, 0.13904 | 500/500, 1.48926, 0.13561 | 500/500, 1.49066, 0.10546 |
| within coarse bin | 1.00 | round | nan | 0/500, NA, NA | 0/500, NA, NA | 0/500, NA, NA | 500/500, 1.49066, 0.10546 |
| within coarse bin | 1.00 | uniform noise | 0.12385 | 500/500, 0.12533, 1.37500 | 500/500, 1.63825, 0.69293 | 500/500, 1.50638, 0.26684 | 500/500, 1.49066, 0.10546 |

At the offset support and h=1, deterministic rounding yielded a mean naive slope of 1.34893. Applying the classical uniform-noise correction increased that estimate to 2.02391, overshooting the true 1.5; in contrast, correct oracle calibration obtained 1.49881. Under actual independent uniform noise at the same support, variance subtraction recovered 1.50027 on average. This contrast is a consequence of distinct observation models, not an implementation defect.

For [0.45,0.55] with h=1, the naive mean slope was 0.07507 and subtraction 0.11263, whereas oracle calibration reached 1.50139 with substantial sampling variability. With h=0.25 this support maps entirely to a single rounded value and no slope can be estimated from W alone under this design. In the independent-noise case with h=1 and this narrow support, classical subtraction returned only 338/500 finite estimates and conditional RMSE was 8.42519; weak signal and an unstable denominator make correction hazardous even under the correct model.

## Verification and limitations

Python 3.12.16 and NumPy 2.3.5; two separate executions gave byte-identical output. Each execution used 2,000 independent latent datasets, 8,000 paired scenario-dataset evaluations (16 million observation rows evaluated), and 950 numerical checks: comparison against direct least squares, conditional moment and population bin-mass identities, and simulation agreement with analytical naive slopes. The conditional-mean correction is an oracle because the latent support and measurement mechanism are known. The conclusions do not establish performance with arbitrary predictor distributions, unknown measurement mechanism or errors, or multiple covariates. A constant observed covariate cannot recover the slope from within-sample variation; a different measurement design or external information is required.

Background: [Stan User's Guide: measurement error and rounding](https://mc-stan.org/docs/stan-users-guide/measurement-error.html); [STRATOS measurement-error guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC7450672/).

## Reproduce

Save the following as `study.py` and execute twice with the versions above. No data downloads are needed.

```python
import numpy as np
import sys
rng=np.random.default_rng(20261231)
R,N=500,2000
beta=1.5
checks=0
def centered(a):
    return a-a.mean(axis=1,keepdims=True)
def moments(a,b):
    return (centered(a)*centered(b)).mean(axis=1), (centered(a)**2).mean(axis=1)
def divide(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan),where=den>1e-12)
def summarize(s):
    m=np.isfinite(s)
    return f"{m.sum()}/{R}, {s[m].mean():.5f}, {np.sqrt(np.mean((s[m]-beta)**2)):.5f}" if m.any() else f"0/{R}, NA, NA"
for name,a,b in [('wide',-3,3),('offset',-.4,1.4),('near boundary',.45,.55),('within coarse bin',-.15,.15)]:
    x=rng.uniform(a,b,(R,N))
    y=beta*x+rng.normal(0,.4,(R,N))
    vxy,vx=moments(x,y)
    truth=divide(vxy,vx)
    for h in (.25,1.):
        for method in ('round','uniform noise'):
            w=np.round(x/h)*h if method=='round' else x+rng.uniform(-h/2,h/2,(R,N))
            lo=np.maximum(a,w-h/2)
            hi=np.minimum(b,w+h/2)
            assert np.all(hi>=lo-1e-12)
            c=(lo+hi)/2
            assert np.all((c>=a-1e-12)&(c<=b+1e-12))
            cov,var=moments(w,y)
            cc,cv=moments(c,y)
            naive=divide(cov,var)
            classical=divide(cov,var-h*h/12)
            calibrated=divide(cc,cv)
            # Verify all finite fit values on 10 datasets with direct least squares.
            for i in range(10):
                for p,s in [(x,truth),(w,naive),(c,calibrated)]:
                    if np.isfinite(s[i]):
                        estimate=np.linalg.lstsq(np.column_stack((np.ones(N),p[i])),y[i],rcond=None)[0][1]
                        np.testing.assert_allclose(estimate,s[i],atol=1e-9,rtol=1e-8)
                        checks+=1
            # Numerical conditional means from uniform density integrals,
            # tested on distinct observed intervals and using exact antiderivatives.
            l=lo[0,:30]; u=hi[0,:30]; ok=(u-l)>1e-10
            np.testing.assert_allclose((u[ok]**2-l[ok]**2)/(2*(u[ok]-l[ok])),c[0,:30][ok],atol=1e-11,rtol=1e-9)
            checks+=int(ok.sum())
            # Moment identity for rounding population under a uniform X:
            if method=='round':
                centers=np.arange(np.floor(a/h)-1,np.ceil(b/h)+2)*h
                L=np.maximum(a,centers-h/2); U=np.minimum(b,centers+h/2)
                m=U>L; centers=centers[m]; L=L[m]; U=U[m]
                p=(U-L)/(b-a); cond=(L+U)/2
                assert np.isclose(p.sum(),1) and np.isclose(np.sum(p*cond),(a+b)/2)
                checks+=2
                ew=p@centers
                popvar=p@((centers-ew)**2)
                popcov=p@((centers-ew)*(cond-(a+b)/2))
            else:
                popvar=(b-a)**2/12+h*h/12
                popcov=(b-a)**2/12
            expected=beta*popcov/popvar if popvar>1e-12 else np.nan
            if np.isfinite(expected):
                # Means agree broadly with exact population moment target.
                assert abs(np.nanmean(naive)-expected)<.04+6*np.nanstd(naive)/np.sqrt(R)
                checks+=1
            print(f"| {name} | {h:.2f} | {method} | {expected:.5f} | {summarize(naive)} | {summarize(classical)} | {summarize(calibrated)} | {summarize(truth)} |")
print('Python',sys.version.split()[0],'NumPy',np.__version__,'datasets',4*2*2*R,'explicit numeric checks',checks)

```
