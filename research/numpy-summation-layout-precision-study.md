# NumPy summation under cancellation: layout, order and precision

**Scope:** Independent numerical study, not an upstream bug report or PR. Python 3.12.16, NumPy 2.3.5, longdouble 63 stored mantissa bits.

NumPy documents that summation accuracy varies with reduction order and axis, and recommends considering higher-precision accumulators. We quantify those tradeoffs with quantized synthetic values.

## Design

Six seeds, matrices with eight columns and 1024 or 4096 rows, large matched opposing values at scales 1e3, 1e6, 1e12 and small residuals in multiples of 1/32. Positive-only control uses positive pairs and residuals. Compare paired, grouped, shuffled and magnitude-sorted values in C/F contiguous arrays, column and whole-array reductions. Float32 with native vs float64 accumulation; float64 with native vs longdouble. Reference math.fsum independently checked against integer fixed-point sums of actual represented values. Longdouble results rounded to binary64 for comparisons.

5,184 reference checks passed; 20,736 reduction comparisons; two complete runs yielded byte-identical output.

## Selected results

| Input | Scale | Accumulator | Layout | Exact matches | Max absolute error |
|---|---:|---|---|---:|---:|
| float32 | 1e3 | float32 | C | 341/384 | 0.375 |
| float32 | 1e3 | float32 | F | 384/384 | 0 |
| float32 | 1e6 | float32 | C | 97/384 | 15744 |
| float32 | 1e6 | float32 | F | 288/384 | 103.34375 |
| float32 | 1e6 | float64 | either | 768/768 | 0 |
| float32 | 1e12 | float64 | C | 295/384 | 1.5 |
| float32 | 1e12 | float64 | F | 364/384 | 0.15625 |
| float64 | 1e12 | float64 | C | 295/384 | 1.5 |
| float64 | 1e12 | float64 | F | 364/384 | 0.15625 |
| float64 | 1e12 | longdouble | either | 768/768 | 0 |

For float32 native at 1e6, C-layout matches by order were 96/96 paired, 1/96 grouped, 0/96 shuffled, 0/96 magnitude; F-layout 96/96, 96/96, 0/96, 96/96 respectively. Positive controls had much smaller normalized error: at float32 1e6 native column sum, max normalized error 8.7628e-6 C, 1.7913e-7 F.

Wider accumulation improved accuracy but did not guarantee exact cancellation at extreme scales. Reordering and contiguity can help but neither guarantees an improvement. This study is limited to synthetic quantized samples, version and platform; no performance or memory measurement. Reference is for values after input dtype conversion, not exact real values before conversion. Wider accumulation cannot recover prior rounding losses. These observations are not a library defect.

Primary references: [NumPy sum 2.3](https://numpy.org/doc/2.3/reference/generated/numpy.sum.html), [Python math.fsum](https://docs.python.org/3.12/library/math.html#math.fsum).

## Reproduce

Save as audit.py; run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit.py.

```python
import numpy as np
import math
import platform
from collections import defaultdict
from statistics import median

SEEDS = range(20261230, 20261236)
SIZES = (1024, 4096)
COLS = 8
SCALES = (1000, 1000000, 1000000000000)
ORDERS = ("paired", "grouped", "shuffled", "magnitude")
GROUPS = ("cancellation", "positive")


def fixture(seed, n, scale, mode, order, dtype):
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, scale]))
    cols = []
    m = n // 4
    for _ in range(COLS):
        large = scale * rng.integers(1, 17, size=m).astype(np.float64)
        small = rng.integers(1, 33, size=2*m).astype(np.float64) / 32
        if mode == "cancellation":
            small *= rng.choice([-1., 1.], size=2*m)
            second = -large
        else:
            second = large.copy()
        grouped = np.r_[large, second, small]
        if order == "paired":
            a = np.r_[np.column_stack([large, second]).ravel(), small]
        elif order == "grouped":
            a = grouped
        elif order == "shuffled":
            a = rng.permutation(grouped)
        else:
            a = grouped[np.argsort(abs(grouped), kind="stable")]
        cols.append(a.astype(dtype))
    return np.column_stack(cols)


def fsum_checked(a):
    values = [float(x) for x in a]
    q = [int(x * 32) for x in values]
    assert all(v == i/32 for v, i in zip(values, q))
    exact = sum(q) / 32
    ref = math.fsum(values)
    assert ref == exact
    return ref


def record(out, ref, records, key):
    out, ref = float(out), float(ref)
    assert math.isfinite(out) and math.isfinite(ref)
    records[key].append(
        (abs(out-ref), abs(out-ref)/max(1., abs(ref)), float(out==ref))
    )


def run():
    print("Python", platform.python_version(), "NumPy", np.__version__,
          "longdouble mantissa", np.finfo(np.longdouble).nmant)
    records = defaultdict(list)
    refs = 0
    for dtype in (np.float32, np.float64):
        for seed in SEEDS:
            for n in SIZES:
                for scale in SCALES:
                    for mode in GROUPS:
                        order_ref = None
                        for order in ORDERS:
                            base = fixture(seed, n, scale, mode, "grouped", dtype)
                            rng = np.random.default_rng(
                                np.random.SeedSequence([seed, n, scale, 1])
                            )
                            a = np.empty_like(base)
                            m = n//4
                            for j in range(COLS):
                                x = base[:,j]
                                if order == "paired":
                                    a[:,j] = np.r_[
                                        np.column_stack(
                                            [x[:m], x[m:2*m]]
                                        ).ravel(), x[2*m:]
                                    ]
                                elif order == "grouped":
                                    a[:,j] = x
                                elif order == "shuffled":
                                    a[:,j] = rng.permutation(x)
                                else:
                                    a[:,j] = x[np.argsort(abs(x), kind="stable")]
                            colref = [fsum_checked(a[:,j]) for j in range(COLS)]
                            flatref = fsum_checked(a.ravel())
                            refs += COLS+1
                            if order_ref is None:
                                order_ref = (colref, flatref)
                            assert (colref, flatref) == order_ref
                            for layout in ("C", "F"):
                                x = np.array(a, order=layout)
                                assert (
                                    x.flags.c_contiguous if layout=="C"
                                    else x.flags.f_contiguous
                                )
                                for accname, acc in (
                                    ("native", dtype),
                                    ("wider", np.float64 if dtype==np.float32
                                     else np.longdouble),
                                ):
                                    y = x.sum(axis=0, dtype=acc)
                                    assert y.dtype == np.dtype(acc)
                                    for o,r in zip(y,colref):
                                        record(
                                            o,r,records,
                                            (dtype.__name__,mode,scale,order,
                                             layout,accname,"axis0")
                                        )
                                    record(
                                        x.sum(dtype=acc),flatref,records,
                                        (dtype.__name__,mode,scale,order,
                                         layout,accname,"flat")
                                    )
    print("oracle checks", refs, "numeric output comparisons",
          sum(len(v) for v in records.values()))
    print("dtype,mode,scale,order,layout,acc,reduction,n,"
          "median_abs,max_abs,max_normalized,exact")
    for dt in ("float32","float64"):
        for mode in GROUPS:
            for scale in SCALES:
                for lay in ("C","F"):
                    for acc in ("native","wider"):
                        for red in ("axis0","flat"):
                            items = [
                                r for k,v in records.items()
                                if k[:3]==(dt,mode,scale)
                                and k[4:]==(lay,acc,red) for r in v
                            ]
                            print(
                                f"{dt},{mode},{scale},all,{lay},{acc},{red},"
                                f"{len(items)},"
                                f"{median(x[0] for x in items):.8g},"
                                f"{max(x[0] for x in items):.8g},"
                                f"{max(x[1] for x in items):.8g},"
                                f"{int(sum(x[2] for x in items))}"
                            )
    print("selected cancellation order effects, "
          "float32 scale=1e6 and float64 scale=1e12")
    for dt,sc in (("float32",1000000),("float64",1000000000000)):
        for order in ORDERS:
            for lay in ("C","F"):
                for acc in ("native","wider"):
                    items=records[(dt,"cancellation",sc,order,lay,acc,"axis0")]
                    print(
                        f"{dt},{sc},{order},{lay},{acc},{len(items)},"
                        f"{max(x[0] for x in items):.8g},"
                        f"{int(sum(x[2] for x in items))}"
                    )
    print("all structural, exact-reference, and permutation controls passed")


if __name__ == "__main__":
    run()
```

Selected executed output, identical across both runs:

```text
Python 3.12.16 NumPy 2.3.5 longdouble mantissa 63
oracle checks 5184 numeric output comparisons 20736
dtype,mode,scale,order,layout,acc,reduction,n,median_abs,max_abs,max_normalized,exact
float32,cancellation,1000,all,C,native,axis0,384,0,0.375,0.29268293,341
float32,cancellation,1000,all,F,native,axis0,384,0,0,0,384
float32,cancellation,1000000,all,C,native,axis0,384,11.71875,15744,13258.105,97
float32,cancellation,1000000,all,C,wider,axis0,384,0,0,0,384
float32,cancellation,1000000,all,F,native,axis0,384,0,103.34375,4.4133333,288
float32,cancellation,1000000,all,F,wider,axis0,384,0,0,0,384
float32,cancellation,1000000000000,all,C,wider,axis0,384,0,1.5,0.17391304,295
float32,cancellation,1000000000000,all,F,wider,axis0,384,0,0.15625,0.010309278,364
float32,positive,1000000,all,C,native,axis0,384,3699.4844,157730.19,8.7627877e-06,0
float32,positive,1000000,all,F,native,axis0,384,371.25,3160.8438,1.7912522e-07,0
float64,cancellation,1000000000000,all,C,native,axis0,384,0,1.5,0.17391304,295
float64,cancellation,1000000000000,all,C,wider,axis0,384,0,0,0,384
float64,cancellation,1000000000000,all,F,native,axis0,384,0,0.15625,0.010309278,364
float64,cancellation,1000000000000,all,F,wider,axis0,384,0,0,0,384
all structural, exact-reference, and permutation controls passed
```
