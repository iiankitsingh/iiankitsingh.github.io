# Numerical conditioning in least squares: comparing NumPy SVD, QR and normal equations

Independent reproducible numerical study | December 30, 2026

## Abstract

This experiment compares three ordinary least-squares calculation methods on 700 synthetic full-rank linear systems with prescribed condition numbers from 1 to 10^12. Forming the normal equations can square the matrix condition number, making coefficient estimates unreliable even when residuals appear small.

At a condition number of approximately 10^8, the normal-equation method produced a median relative coefficient error of **11.79%**, while NumPy's SVD-based least-squares solver produced approximately 4.07e-10. In 96 of 100 trials, normal equations produced coefficient errors exceeding 1% despite relative residuals below 1e-7.

## Experimental design

- 7 conditioning levels, 100 independent synthetic designs per level.
- 64 observations and 12 coefficients per design.
- Known generating coefficients and geometrically spaced singular values.
- Three methods: numpy.linalg.lstsq, reduced QR followed by triangular-system solution, and direct solution of the normal equations.
- 2,100 fitted coefficient vectors; 214,336 validation checks covering orthogonality, singular values, rank, exact dyadic controls and well-conditioned coefficient recovery.
- Python 3.12.16, NumPy 2.3.5, float64 calculations.
- Two separate executions produced identical results.

Relative coefficient error is the Euclidean norm of estimated minus generating coefficients divided by the norm of the generating coefficients. Relative residual is the norm of fitted minus observed response divided by the response norm.

## Results

Median relative coefficient error:

| Approximate condition number | SVD | QR | Normal equations |
|---:|---:|---:|---:|
| 1 | 6.10e-16 | 2.82e-16 | 2.58e-16 |
| 100 | 2.06e-15 | 1.59e-15 | 1.63e-13 |
| 10,000 | 6.04e-14 | 8.57e-14 | 1.16e-9 |
| 1,000,000 | 4.51e-12 | 7.72e-12 | 9.25e-6 |
| 100,000,000 | 4.07e-10 | 6.79e-10 | 0.117945 |
| 10,000,000,000 | 3.96e-8 | 4.73e-8 | 1.672402 |
| 1,000,000,000,000 | 2.88e-6 | 4.51e-6 | 2.494142 |

All 2,100 fitted vectors were finite. Across all trials, neither SVD nor QR exceeded 1% relative coefficient error. Normal equations exceeded that threshold in 296 trials, including 268 with a relative residual below 1e-7.

## Reproduction

Save as least_squares_conditioning.py and execute: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python least_squares_conditioning.py

~~~python
import numpy as np, sys
from collections import defaultdict
from math import log10

print("Python",sys.version.split()[0],"NumPy",np.__version__)
rng=np.random.default_rng(20261230)
levels=[0,2,4,6,8,10,12]
methods=["SVD","QR","Normal"]
stats=defaultdict(list)
checks=0
n,p=64,12

# Independent exact diagonal binary powers and dyadic coefficients.
D=np.diag(2.0**(-np.arange(p)))
beta=np.arange(1.,p+1.)/8
y=D@beta
for x in (np.linalg.lstsq(D,y,rcond=None)[0],
          np.linalg.solve(D.T@D,D.T@y),
          np.linalg.solve(D,y)):
    np.testing.assert_array_equal(x,beta); checks+=p

for exponent in levels:
    for trial in range(100):
        U=np.linalg.qr(rng.normal(size=(n,p)), mode="reduced")[0]
        V=np.linalg.qr(rng.normal(size=(p,p)))[0]
        s=np.geomspace(1,10.0**(-exponent),p)
        A=(U*s)@V.T
        beta=rng.normal(size=p)
        y=A@beta

        # Check construction and rank using observed singular values.
        obs=np.linalg.svd(A,compute_uv=False)
        np.testing.assert_allclose(U.T@U,np.eye(p),atol=2e-14,rtol=0); checks+=p*p
        np.testing.assert_allclose(V.T@V,np.eye(p),atol=2e-14,rtol=0); checks+=p*p
        np.testing.assert_allclose(obs,s,rtol=2e-3,atol=0); checks+=p
        x,_,rank,_=np.linalg.lstsq(A,y,rcond=None)
        assert rank==p; checks+=1

        Q,R=np.linalg.qr(A,mode="reduced")
        candidates={"SVD":x,"QR":np.linalg.solve(R,Q.T@y)}
        try:
            candidates["Normal"]=np.linalg.solve(A.T@A,A.T@y)
        except np.linalg.LinAlgError:
            candidates["Normal"]=None

        for name,b in candidates.items():
            if b is None or not np.isfinite(b).all():
                stats[exponent,name].append((np.inf,np.inf))
            else:
                stats[exponent,name].append(
                    (np.linalg.norm(b-beta)/np.linalg.norm(beta),
                     np.linalg.norm(A@b-y)/np.linalg.norm(y))
                )

        # Well-conditioned designs must recover beta accurately.
        if exponent==0:
            for b in candidates.values():
                np.testing.assert_allclose(b,beta,rtol=1e-12,atol=1e-12)
                checks+=p

print("Independent check count:",checks)
print("log10_kappa method finite median_rel_coef p90_rel_coef "
      "median_rel_residual coef_err_gt_1pct "
      "residual_lt_1e-7_and_coef_err_gt_1pct")
for k in levels:
    for name in methods:
        a=np.array(stats[k,name])
        finite=np.isfinite(a).all(axis=1)
        f=a[finite]
        print(k,name,int(finite.sum()),*(f"{z:.9g}" for z in [
            np.median(f[:,0]),np.quantile(f[:,0],.9),np.median(f[:,1])]),
            int((a[:,0]>.01).sum()),
            int(((a[:,1]<1e-7)&(a[:,0]>.01)).sum()))
~~~

### Observed output

~~~text
Python 3.12.16 NumPy 2.3.5
Independent check count: 214336
log10_kappa method finite median_rel_coef p90_rel_coef median_rel_residual coef_err_gt_1pct residual_lt_1e-7_and_coef_err_gt_1pct
0 SVD 100 6.1003864e-16 7.89625173e-16 6.15747577e-16 0 0
0 QR 100 2.82309793e-16 3.59819918e-16 3.09701991e-16 0 0
0 Normal 100 2.58435091e-16 3.44011875e-16 2.80312736e-16 0 0
2 SVD 100 2.06156955e-15 3.28991523e-15 9.29636208e-16 0 0
2 QR 100 1.58812636e-15 3.09219518e-15 3.16959946e-16 0 0
2 Normal 100 1.62730438e-13 3.69673335e-13 6.88899644e-15 0 0
4 SVD 100 6.03676434e-14 1.56634481e-13 3.0691754e-15 0 0
4 QR 100 8.56882188e-14 1.76133416e-13 2.80606807e-16 0 0
4 Normal 100 1.16497269e-09 2.61291485e-09 5.14325621e-13 0 0
6 SVD 100 4.50796648e-12 1.19684107e-11 1.8406884e-15 0 0
6 QR 100 7.71687998e-12 1.64688259e-11 2.9158786e-16 0 0
6 Normal 100 9.2529427e-06 2.77902227e-05 4.19762165e-11 0 0
8 SVD 100 4.07119516e-10 1.40012718e-09 2.19989301e-15 0 0
8 QR 100 6.78960526e-10 1.58926824e-09 2.80153881e-16 0 0
8 Normal 100 0.117944788 0.278217098 5.19160316e-09 96 96
10 SVD 100 3.95929129e-08 9.94361407e-08 2.04488361e-15 0 0
10 QR 100 4.73220219e-08 1.7136196e-07 3.07527035e-16 0 0
10 Normal 100 1.67240209 13.6725486 1.62762967e-08 100 85
12 SVD 100 2.87937011e-06 1.15381809e-05 9.51175351e-16 0 0
12 QR 100 4.5070656e-06 1.60735366e-05 3.08130793e-16 0 0
12 Normal 100 2.49414193 11.2836853 1.47619224e-08 100 87
~~~

## Interpretation and limitations

In exact arithmetic, for full-column-rank A, the condition number of A transpose times A is the square of the condition number of A. Matrix multiplication in finite precision can therefore discard information useful for estimating coefficients. A small residual alone is not proof that coefficients are accurately estimated.

This study uses noiseless, synthetic, moderate-dimensional systems with float64 inputs. The generating coefficients are known, but the generated response is itself subject to floating-point rounding. Results measure recovery of those generating coefficients, not error against an exact-arithmetic solution of the rounded system. Exact numerical outcomes can vary with BLAS/LAPACK implementations. Rank-deficient, noisy, regularized and sparse regression systems were not evaluated.

This is an independent demonstration of established numerical behavior, not a claim of a NumPy defect or an upstream contribution.

Documentation: [NumPy least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html), [NumPy QR decomposition](https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html).
