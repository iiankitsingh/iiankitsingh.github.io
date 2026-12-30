# Finite-difference precision and step-size selection

Independent reproducible numerical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5.

Compare forward/central numerical derivatives with analytic derivatives for sine, exponential, log1p, and cubic. 91 points 0.1–1.9; 77 log-spaced steps 1e−20–1e−1, float32 and float64. Executed 616 configurations, 112,112 derivative evaluations, 1,864 controls.

|Precision|Function|Best forward step|Forward RMSE|Best central step|Central RMSE|
|---|---|---:|---:|---:|---:|
|float32|sin|3.162e−4|1.637e−4|3.162e−3|4.778e−6|
|float32|exp|5.623e−4|9.398e−4|3.162e−3|3.361e−5|
|float32|log1p|3.162e−4|1.089e−4|5.623e−3|4.537e−6|
|float32|cubic|5.623e−4|1.729e−3|3.162e−3|2.823e−5|
|float64|sin|1.000e−8|5.569e−9|5.623e−6|4.701e−12|
|float64|exp|1.000e−8|2.332e−8|3.162e−6|3.508e−11|
|float64|log1p|1.778e−8|3.724e−9|5.623e−6|6.281e−12|
|float64|cubic|1.000e−8|2.622e−8|3.162e−6|4.404e−11|

Central best RMSE lower in all configurations. At smallest step both perturbed arguments collapsed to original at all 91 points for both precisions.

## Reproduction

```python
import sys
import numpy as np
print(sys.version.split()[0], np.__version__)
points = np.linspace(.1, 1.9, 91)
funcs = [("sin", np.sin, lambda x: np.cos(x)),
         ("exp", np.exp, np.exp),
         ("log1p", np.log1p, lambda x: 1/(1+x)),
         ("cubic", lambda x: x*x*x, lambda x: 3*x*x)]
checks = 0
for dt in (np.float32, np.float64):
    for name, f, df in funcs:
        x = points.astype(dt)
        ref = df(x.astype(np.float64))
        vals = []
        for h in np.logspace(-20, -1, 77):
            h = dt(h)
            p, q = x+h, x-h
            a = (f(p)-f(x))/h
            b = (f(p)-f(q))/(dt(2)*h)
            assert a.dtype == dt and b.dtype == dt
            assert np.isfinite(a).all() and np.isfinite(b).all()
            assert (p >= x).all() and (q <= x).all()
            checks += 3
            vals.append((float(h),
                         np.sqrt(np.mean((a.astype(float)-ref)**2)),
                         np.sqrt(np.mean((b.astype(float)-ref)**2)),
                         int((p == x).sum()), int((q == x).sum())))
        z = np.asarray(vals)
        best_a = z[z[:, 1].argmin()]
        best_b = z[z[:, 2].argmin()]
        print(dt.__name__, name, "forward h/rmse", best_a[:2],
              "central h/rmse", best_b[[0, 2]], "collapsed fine", z[0, 3:].astype(int))
        assert np.all(z[0, 3:] == len(x))
        assert best_b[2] < best_a[1]
        checks += 2
print("cases", 2*4*77, "derivative evaluations", 2*4*77*len(points)*2, "checks", checks)
```

Verified summary: cases 616 derivative evaluations 112112 checks 1864.

Limits: truncation vs rounding; grid-search optima on noiseless smooth 1D functions only. Reference analytic derivatives evaluated in float64 rather than arbitrary precision. Not optimal steps for noise, multidimensional gradients, boundaries or nonsmooth functions. No upstream defect, submission, merge or endorsement claimed.
