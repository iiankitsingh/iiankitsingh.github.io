# Shape-preserving interpolation on monotone data

Independent reproducible numerical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

Compare default CubicSpline, PchipInterpolator and piecewise linear interpolation on exponential growth, saturation, sigmoid and quadratic functions. 5,9,17 knots, uniform and 30 seeded random grids per configuration. 129 points per interval. Check original knots, local bounds, sampled monotonicity and normalized RMSE. Executed 372 scenarios, 1,116 fits, 1,343,664 evaluations and 3,348 assertions.

|Interpolator|Overshoot configurations|Sampled monotonicity failures|
|---|---:|---:|
|Cubic spline|169/372|171/372|
|PCHIP|0/372|0/372|
|Linear|0/372|0/372|

Selected random-grid results:

|Function|Knots|Cubic overshoot cases of 30|Max cubic overshoot (response range)|Median cubic NRMSE|Median PCHIP NRMSE|
|---|---:|---:|---:|---:|---:|
|Exponential|5|16|3.90%|0.015144|0.021402|
|Saturation|5|29|55.01%|0.062187|0.050616|
|Sigmoid|5|30|94.11%|0.120186|0.094248|
|Sigmoid|9|30|60.22%|0.030664|0.024107|
|Sigmoid|17|26|4.13%|0.003879|0.007732|

PCHIP preserves sampled monotonicity; smooth cubic spline can have better approximation accuracy and reproduces quadratic to numerical precision.

## Reproduction

```python
import sys
import numpy as np
import scipy
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d
from collections import defaultdict

print(sys.version.split()[0], np.__version__, scipy.__version__)
fns = {
    "exponential": lambda x: np.exp(5*x),
    "saturation": lambda x: 1-np.exp(-12*x),
    "sigmoid": lambda x: 1/(1+np.exp(-22*(x-.5))),
    "quadratic": lambda x: x*x,
}
r = defaultdict(list)
checks = ncases = evaluations = 0
for name, f in fns.items():
    for n in (5, 9, 17):
        for grid in ("uniform", "random"):
            for seed in range(30):
                rng = np.random.default_rng(seed + 12030)
                x = (np.linspace(0, 1, n) if grid == "uniform"
                     else np.r_[0., np.sort(rng.uniform(0, 1, n-2)), 1.])
                if grid == "uniform" and seed > 0:
                    continue
                y = f(x)
                z = (x[:-1, None] + np.linspace(0, 1, 129)
                     * (x[1:] - x[:-1])[:, None]).ravel()
                ref = f(z)
                assert (np.diff(y) > 0).all()
                checks += 1
                nc = 0
                for kind, model in (("cubic", CubicSpline(x, y)),
                                    ("pchip", PchipInterpolator(x, y)),
                                    ("linear", interp1d(x, y))):
                    values = model(z)
                    assert np.allclose(model(x), y, rtol=1e-12, atol=1e-12)
                    checks += 1
                    scale = y[-1] - y[0]
                    v = values.reshape(n-1, 129)
                    over = np.maximum(np.maximum(y[:-1, None] - v,
                                                 v - y[1:, None]), 0).max() / scale
                    monotone = np.diff(values).min() / scale
                    flag = int(over > 1e-10)
                    neg = int(monotone < -1e-10)
                    if kind != "cubic":
                        assert not flag and not neg
                        checks += 2
                    err = np.sqrt(np.mean((values-ref)**2)) / scale
                    r[name, n, grid, kind].append((flag, neg, over, err))
                    evaluations += len(z)
                    nc += 1
                assert nc == 3
                checks += 1
                ncases += 1
print("scenarios", ncases, "fits", ncases*3, "checks", checks, "evaluations", evaluations)
for name in fns:
    for n in (5, 9, 17):
        for grid in ("uniform", "random"):
            for kind in ("cubic", "pchip", "linear"):
                q = np.array(r[name, n, grid, kind])
                print(name, n, grid, kind, len(q), int(q[:, 0].sum()),
                      int(q[:, 1].sum()), round(q[:, 2].max(), 8),
                      round(np.median(q[:, 3]), 8))
```

Verified summary: scenarios 372 fits 1116 checks 3348 evaluations 1343664.

Limitations: noiseless examples, sampled not continuous monotonicity checks, equal points per interval rather than spatially weighted integral RMSE. Choose interpolation according to meaningful shape constraints and approximation objective. No upstream defect, submission, merge or endorsement claimed.
