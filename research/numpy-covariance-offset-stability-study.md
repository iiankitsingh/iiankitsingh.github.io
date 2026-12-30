# Covariance under large floating-point offsets: a numerical reproducibility study

Independent numerical study · 2026-12-30

## Question and design

Covariance is mathematically translation-invariant, but floating-point evaluation of equivalent formulas can differ substantially. Synthetic integer observations at n=8,64,512, 16 draws per size, two floating-point types, seven offsets (zero through 2^52), correlated, independent and constant-variable scenarios. Five estimates were compared against exact sample covariance of the stored floating-point observations using integer arithmetic and rational fractions. Tolerance: absolute error ≤ 1e-5 × max(1, |reference|).

## Results

| Input | Method | Within tolerance | Maximum absolute error |
|---|---|---:|---:|
| float32 | Raw moments | 734/1008 | 76,695,844.7 |
| float32 | Raw moments float64 | 926/1008 | .075397 |
| float32 | Direct centering | 897/1008 | 2.606654 |
| float32 | NumPy cov | 1008/1008 | 2.84e-14 |
| float32 | Shift then center | 1008/1008 | .00002213 |
| float64 | Raw moments | 595/1008 | 6.77e15 |
| float64 | Raw moments float64 | 595/1008 | 6.77e15 |
| float64 | Direct centering | 866/1008 | .446429 |
| float64 | NumPy cov | 866/1008 | .446429 |
| float64 | Shift then center | 1008/1008 | 0 |

At float64 offset 2^32, raw moments returned zero for all 96 nonconstant scenarios despite nonzero exact covariance. Both centered methods passed all 96. At 2^52, default covariance passed 27/144 cases (including 16/48 constant cases); shifted passed all 144.

1,442 exact translation controls and 672 constant-variable reference controls passed. 574 scenarios experienced input quantization. 2,016 scenarios, 10,080 estimates. Two executions produced identical output.

## Reproduce

Python 3.12.16, NumPy 2.3.5.

```python
import platform
from collections import defaultdict
from fractions import Fraction
import numpy as np

def oracle(x, y):
    a, b = [int(v) for v in x], [int(v) for v in y]
    assert all(float(i) == float(v) for i, v in zip(a, x))
    assert all(float(i) == float(v) for i, v in zip(b, y))
    n = len(a)
    return Fraction(n * sum(i*j for i, j in zip(a, b)) - sum(a)*sum(b), n*(n-1))

def raw(x, y):
    n = len(x)
    return (np.mean(x*y) - np.mean(x)*np.mean(y)) * (n/(n-1))

def centered(x, y):
    return np.dot(x-x.mean(), y-y.mean()) / (len(x)-1)

def shifted(x, y):
    return centered(x-x[0], y-y[0])

def estimates(x, y):
    return (raw(x, y), raw(x.astype("float64"), y.astype("float64")),
            centered(x, y), np.cov(x, y)[0, 1], shifted(x, y))

methods = ("raw_native", "raw64", "center_native", "cov_default", "shift_native")
stats = defaultdict(lambda: [0, 0, 0.0, 0, 0])
invariance = loss = zero_checks = checks = 0
rng = np.random.default_rng(20261230)

for n in (8, 64, 512):
    for seed in range(16):
        a = rng.integers(-16, 17, n)
        noise = rng.integers(-16, 17, n)
        for mode, b in (("correlated", 2*a+noise), ("independent", noise),
                        ("constant", np.full(n, 7))):
            exact0 = oracle(a, b)
            for dtype in (np.float32, np.float64):
                for exponent in (-1, 8, 16, 24, 32, 48, 52):
                    off = 0 if exponent == -1 else 2**exponent
                    x = (a.astype("float64")+off).astype(dtype)
                    y = (b.astype("float64")-off).astype(dtype)
                    ref = oracle(x, y)
                    preserved = (np.array_equal(x.astype("float64")-off, a)
                                 and np.array_equal(y.astype("float64")+off, b))
                    if preserved:
                        assert ref == exact0
                        invariance += 1
                    else:
                        loss += 1
                    if mode == "constant":
                        assert ref == 0
                        zero_checks += 1
                    exact = float(ref)
                    for k, est in zip(methods, estimates(x, y)):
                        err = abs(float(est)-exact)
                        good = err <= 1e-5*max(1, abs(exact))
                        row = stats[(dtype.__name__, exponent, mode, k)]
                        row[0] += 1
                        row[1] += good
                        row[2] = max(row[2], err)
                        row[3] += int(ref != 0 and float(est)*exact < 0)
                        row[4] += int(ref != 0 and est == 0)
                        checks += 1
print(platform.python_version(), np.__version__)
print("scenario_count", invariance+loss, "method_checks", checks,
      "exact_translation_controls", invariance, "quantized", loss, "zero_controls", zero_checks)
print("dtype exponent mode method total pass max_abs_err wrong_sign false_zero")
for dt in ("float32", "float64"):
    for exp in (-1, 8, 16, 24, 32, 48, 52):
        for mode in ("correlated", "independent", "constant"):
            for k in methods:
                r = stats[(dt, exp, mode, k)]
                print(dt, exp, mode, k, *r[:2], f"{r[2]:.9g}", *r[3:])
```

Observed output:

```text
3.12.16 2.3.5
scenario_count 2016 method_checks 10080 exact_translation_controls 1442 quantized 574 zero_controls 672
float32 24 correlated raw_native 48 0 38348188.2 17 21
float32 24 correlated cov_default 48 48 2.84217094e-14 0 0
float32 24 correlated shift_native 48 48 2.21267372e-05 0 0
float64 32 correlated raw_native 48 0 265.946429 0 48
float64 32 independent raw_native 48 0 44.3214286 0 48
float64 52 correlated cov_default 48 7 0.267857143 0 0
float64 52 independent cov_default 48 4 0.446428571 1 0
float64 52 constant cov_default 48 16 0.388888889 0 0
float64 52 correlated shift_native 48 48 0 0 0
float64 52 independent shift_native 48 48 0 0 0
float64 52 constant shift_native 48 48 0 0 0
```

## Interpretation and limitations

Raw moments subtract potentially large nearly equal quantities. Direct centering avoids that cancellation but the mean may itself be rounded at a large offset. Subtracting an initial observation reduces the scale on which the mean is evaluated. No algorithm can recover differences already lost during conversion.

Synthetic integer-valued observations, two dtypes, fixed offsets and unweighted sample covariance only. Does not establish behavior for overflow, arbitrary fractional data, missingness, weighted covariance or streaming methods. Not an upstream defect report, contribution or peer-reviewed publication.
