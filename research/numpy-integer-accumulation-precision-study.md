# Integer accumulation precision and dtype selection in NumPy

Independent reproducible numerical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5.

Synthetic count and measurement totals compared against exact Python integers, with explicit narrow/default/int64 summation, weighted measurements and floating-point totals. 840 numerical stress cases, 80 small controls, 1,880 successful numerical comparisons.

|Input dtype|Narrow sum mismatches|Default|Int64|
|---|---:|---:|---:|
|int16|120/120|0/120|0/120|
|int32|120/120|0/120|0/120|

Narrow sums matched fixed-width modular arithmetic. For each dtype, widening only after multiplication mismatched 120/120 totals; widening before multiplication gave 0/120. All 23,360 individual products per dtype exceeded narrow signed range. Widening afterward cannot recover information.

|Approximate individual counter|Float64 total mismatches|Int64 mismatches|Max absolute float64 error|
|---:|---:|---:|---:|
|2^40|0/120|0/120|0|
|2^50|99/120|0/120|148|
|2^53|118/120|0/120|951|

80 small controls remained exact under both narrow and wide arithmetic.

## Reproduction

```python
import numpy as np
import sys
print(sys.version.split()[0], np.__version__)
rng = np.random.default_rng(20261230)
checks = 0
for dt in (np.int16, np.int32):
    hi = 30000 if dt == np.int16 else 2000000000
    lo = hi // 2
    bad_n = bad_w = bad_default = 0
    for n in (8, 64, 512):
        for i in range(40):
            a = rng.integers(lo, hi + 1, n, dtype=dt)
            exact = sum(map(int, a))
            narrow = int(a.sum(dtype=dt))
            wide = int(a.sum(dtype=np.int64))
            default = int(a.sum())
            bits = np.iinfo(dt).bits
            signed = (exact + 2**(bits - 1)) % 2**bits - 2**(bits - 1)
            assert narrow == signed
            assert wide == exact
            assert default == exact
            checks += 3
            bad_n += narrow != exact
            bad_w += wide != exact
            bad_default += default != exact
    print(dt.__name__, 120, bad_n, bad_w, bad_default)
for dt in (np.int16, np.int32):
    bad_product = bad_cast_late = bad_early = 0
    hi = 1000 if dt == np.int16 else 100000
    lo = hi // 2
    for n in (8, 64, 512):
        for i in range(40):
            count = rng.integers(lo, hi + 1, n, dtype=dt)
            measure = rng.integers(lo, hi + 1, n, dtype=dt)
            exact = sum(int(x)*int(y) for x,y in zip(count,measure))
            late = int((count * measure).sum(dtype=np.int64))
            early = int((count.astype(np.int64)*measure.astype(np.int64)).sum())
            bits = np.iinfo(dt).bits
            wrapped = sum((int(x)*int(y)+2**(bits-1))%2**bits-2**(bits-1)
                          for x,y in zip(count,measure))
            assert late == wrapped
            assert early == exact
            checks += 2
            bad_cast_late += late != exact
            bad_early += early != exact
            bad_product += sum(int(x) != int(y)*int(z)
                               for x,y,z in zip(count*measure,count,measure))
    print("product", dt.__name__,120,bad_cast_late,bad_early,bad_product)
for lo in (2**40, 2**50, 2**53):
    failures = wide_bad = maxerr = 0
    for n in (8, 64, 512):
        for i in range(40):
            a = rng.integers(lo, lo + 1024, n, dtype=np.int64)
            exact = sum(map(int,a))
            wide = int(a.sum(dtype=np.int64))
            approx = int(a.sum(dtype=np.float64))
            assert wide == exact
            checks += 1
            failures += approx != exact
            wide_bad += wide != exact
            maxerr = max(maxerr,abs(approx-exact))
    print("float", lo,120,failures,wide_bad,maxerr)
for dt in (np.int16,np.int32):
    for i in range(40):
        a = rng.integers(0,10,32,dtype=dt)
        b = rng.integers(0,10,32,dtype=dt)
        exact = sum(map(int,a))
        weighted = sum(int(x)*int(y) for x,y in zip(a,b))
        assert int(a.sum(dtype=dt)) == int(a.sum(dtype=np.int64)) == exact
        assert int((a*b).sum(dtype=dt)) == int((a*b).sum(dtype=np.int64)) == weighted
        checks += 4
print("840 stress cases, 80 small controls, numerical comparisons",checks)
```

Verified output: 840 stress cases, 80 small controls, numerical comparisons 1880.

Limits: intentionally selected ranges; no estimate of real-world prevalence. All exact totals fit signed int64 here; larger values require different representation. Platform default accumulator may differ. This is numerical behavior, not an upstream defect, submission, endorsement or merge claim.
