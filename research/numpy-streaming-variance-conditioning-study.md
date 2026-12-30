# Streaming variance under large offsets: a reproducible NumPy study

**Environment:** Python 3.12.16, NumPy 2.3.5. **Data:** deterministic synthetic arrays.

We evaluated population variance on 600 arrays with large additive offsets using exact rational arithmetic on the actual represented inputs. Across 13,200 comparisons, subtracting a common origin before accumulation improved agreement and consistency across streaming partitions. Two executions produced identical output.

| Method | Within reference tolerance |
|---|---:|
| NumPy variance, native precision | 270/600 |
| Naive binary64 second-moment subtraction | 325/600 |
| NumPy variance, binary64 | 448/600 |
| Shift-first NumPy variance, binary64 | 600/600 |
| Raw binary64 Welford accumulation | 424/600 |
| Shift-first Welford | 600/600 |
| Raw Chan chunk merging | 3468/4800 |
| Shift-first Chan merging | 4800/4800 |

Eight partition/order configurations per input; maximum spread between raw Chan results was 46, versus 1.066e-13 with a common origin. Tolerance: 1e-10 times max(1, abs(reference)). Native float32 is compared descriptively against this demanding binary64 criterion, not its API contract.

For 257 float64 observations around 2**53, exact represented variance was 47.77525776317582, naive second-moment subtraction 0, NumPy 48.01945525291829, raw Welford 53.88715953307393, and shift-first Welford 47.77525776317584. Raw Chan range 48.97825742859994–53.88715953307393; shifted range 47.77525776317582–47.77525776317584.

In 160 datasets input rounding altered the variance compared with intended integer residuals. Centering cannot recover information lost before the computation. A fixed shared origin across chunks is important; this bounded synthetic study neither asserts a defect nor guarantees universal accuracy. Finite inputs and appropriate overflow handling remain necessary.

## Reproduction

```python
import sys
from collections import defaultdict
from fractions import Fraction
import numpy as np

def exact_var(xs):
    v = [Fraction(float(x)) for x in xs]
    n = len(v)
    return sum(x*x for x in v)/n - (sum(v)/n)**2

def welford(a):
    n = 0
    m = 0.
    s = 0.
    for v in a:
        x = float(v)
        n += 1
        d = x-m
        m += d/n
        s += d*(x-m)
    return n, m, s

def combine(a, b):
    n, m, s = a
    k, u, t = b
    if not n:
        return b
    if not k:
        return a
    d = u-m
    return n+k, m+d*k/(n+k), s+t+d*d*n*k/(n+k)

def chan(a, block, balanced):
    states = [welford(a[i:i+block]) for i in range(0, len(a), block)]
    if balanced:
        while len(states) > 1:
            states = [
                combine(states[i], states[i+1]) if i+1 < len(states) else states[i]
                for i in range(0, len(states), 2)
            ]
        n, m, s = states[0]
    else:
        total = (0, 0., 0.)
        for state in states:
            total = combine(total, state)
        n, m, s = total
    return s/n

def check():
    rng = np.random.default_rng(82630)
    rows = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0., 0.])
    examples = {}
    for dtype, p in [(np.float32, 24), (np.float64, 53)]:
        for exponent in [None, p-8, p-3, p, p+4]:
            offset = 0 if exponent is None else 2**exponent
            label = '0' if exponent is None else '2^'+str(exponent)
            for n in (17, 64, 257, 1024):
                for pattern in ('uniform', 'skew', 'constant'):
                    for rep in range(5):
                        if pattern == 'uniform':
                            z = rng.integers(-12, 13, n)
                        elif pattern == 'skew':
                            z = rng.choice([0, 1, 2, 7, 12], n, p=[.55, .2, .15, .08, .02])
                        else:
                            z = np.full(n, 3)
                        a = np.array([offset+int(v) for v in z], dtype=dtype)
                        a64 = a.astype(np.float64)
                        ref = exact_var(a)
                        ideal = exact_var(z)
                        ref64 = float(ref)
                        tol = 1e-10*max(1., ref64)
                        ok = lambda v: abs(v-ref64) <= tol
                        native = float(np.var(a))
                        naive = float(np.mean(a64*a64)-np.mean(a64)**2)
                        centered = float(np.var(a64))
                        shifted = a64-a64[0]
                        first = float(np.var(shifted))
                        wr = welford(a64)[2]/n
                        ws = welford(shifted)[2]/n
                        raw = [chan(a64, b, t) for b in (1, 7, 64, n) for t in (False, True)]
                        stable = [chan(shifted, b, t) for b in (1, 7, 64, n) for t in (False, True)]
                        row = rows[(dtype.__name__, label)]
                        row[0] += 1
                        row[1] += ref != ideal
                        row[2] += ok(native)
                        row[3] += ok(naive)
                        row[4] += ok(centered)
                        row[5] += ok(first)
                        row[6] += ok(wr)
                        row[7] += ok(ws)
                        row[8] += sum(map(ok, raw))
                        row[9] += sum(map(ok, stable))
                        row[10] = max(row[10], max(raw)-min(raw))
                        row[11] = max(row[11], max(stable)-min(stable))
                        assert ok(first) and ok(ws) and all(map(ok, stable))
                        if (dtype == np.float64 and exponent == 53
                                and n == 257 and pattern == 'uniform' and rep == 0):
                            examples['selected'] = (
                                str(ref), str(ideal), native, naive, centered, first,
                                wr, ws, min(raw), max(raw), min(stable), max(stable))
    print(sys.version.split()[0], np.__version__)
    print('dtype offset cases quantized native naive64 centered64 shift64 rawW shiftW rawChan shiftChan rawRange shiftRange')
    for key, row in rows.items():
        print(*key, *row[:10], f'{row[10]:.12g}', f'{row[11]:.12g}')
    print('totals', *[sum(row[i] for row in rows.values()) for i in range(10)])
    print('example', examples)

check()
```

Verified output:

```text
3.12.16 2.3.5
dtype offset cases quantized native naive64 centered64 shift64 rawW shiftW rawChan shiftChan rawRange shiftRange
float32 0 60 0 34 60 60 60 60 60 480 480 8.52651282912e-14 8.52651282912e-14
float32 2^16 60 0 32 40 60 60 60 60 480 480 5.86979354011e-11 4.97379915032e-14
float32 2^21 60 0 11 23 60 60 59 60 475 480 1.64688884752e-09 1.06581410364e-13
float32 2^24 60 40 5 22 60 60 43 60 367 480 1.46406691215e-08 7.81597009336e-14
float32 2^28 60 40 40 40 60 60 42 60 356 480 1.53043444584e-07 6.39488462184e-14
float64 0 60 0 60 60 60 60 60 60 480 480 9.23705556488e-14 8.52651282912e-14
float64 2^45 60 0 32 20 32 60 20 60 187 480 0.141423225403 6.39488462184e-14
float64 2^50 60 0 11 10 11 60 20 60 161 480 1.58984375 5.68434188608e-14
float64 2^53 60 40 5 10 5 60 20 60 162 480 20.8276536658 5.68434188608e-14
float64 2^57 60 40 40 40 40 60 40 60 320 480 46 9.23705556488e-14
totals 600 160 270 325 448 600 424 600 3468 4800
example {'selected': ('3155508/66049', '3137878/66049', 48.01945525291829, 0.0, 48.01945525291829, 47.77525776317582, 53.88715953307393, 47.77525776317584, 48.97825742859994, 53.88715953307393, 47.77525776317582, 47.77525776317584)}
```

Independent research, not an upstream pull request or affiliation claim.
