# Logit-space binary cross-entropy: numerical accuracy and model-ranking sensitivity

Independent reproducible numerical study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. For signed margin m=(2y−1)z, binary cross-entropy is log(1+exp(−m)). Does calculating probabilities first preserve this score?

## Method and results

581 finite logits from −1000 to +1000, two labels, two floating-point types: 2,324 observations, compared to a 500-digit Decimal reference. Agreement tolerance: eight machine epsilons relative plus two smallest representable subnormal steps.

| Measure | Float32 | Float64 |
|---|---:|---:|
| Observations |1162|1162|
| −log_expit agrees |1162|1162|
| logaddexp agrees |1162|1162|
| Probability-based loss agrees |553|592|
| Epsilon-clipped loss agrees |81|164|
| Probability-based infinite loss |370|247|
| Avoidable probability-based zeros |190|195|
| Avoidable logit-space zeros |0|0|
| Probability-subtraction derivative agrees |946|902|
| Signed-sigmoid derivative agrees |1116|1154|
| Non-overflowing derivative agrees |1162|1162|

An avoidable zero is zero where reference magnitude exceeds half the smallest positive subnormal. Genuinely unrepresentable values are not failures.

100 synthetic held-out datasets of 1,000 observations, exactly ten incorrect predictions, identical classifications across configurations. Model A mean stable loss 0.3880906 in both types; confidence scaling for B changes log-loss while retaining 99% classification accuracy.

|B logit scale|B stable loss|B clipped float32|B clipped float64|Incorrect preference for B (each dtype)|
|---:|---:|---:|---:|---:|
|20|0.2012020|0.1594240|0.2012020|0/100|
|40|0.4024039|0.1594240|0.3555205|79/100|
|80|0.8048078|0.1594240|0.3604365|100/100|
|120|1.2072117|0.1594240|0.3604365|100/100|
|200|2.0120195|0.1594240|0.3604365|100/100|
|1000|10.0600977|0.1594240|0.3604365|100/100|

Incorrect preference means stable score ranks A above B, but clipped score ranks B above A. Clipping introduces a different scoring convention. These experiments are not evidence of a defect in SciPy or NumPy; both logit-space primitives correctly matched the reference.

## Reproduction

```python
import sys
from decimal import Decimal, localcontext
import numpy as np
import scipy
from scipy.special import expit, log_expit

def oracle(m):
    with localcontext() as ctx:
        ctx.prec = 500
        m = Decimal.from_float(float(m))
        t = (-abs(m)).exp()
        loss = (1 + t).ln() + max(-m, Decimal(0))
        dmag = t / (1 + t) if m >= 0 else 1 / (1 + t)
        return float(loss), float(dmag)

def methods(x, y):
    s = (2 * y - 1).astype(x.dtype)
    m = s * x
    p = expit(x)
    eps = np.finfo(x.dtype).eps
    clipped = np.clip(p, eps, 1 - eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        naive = np.where(y == 1, -np.log(p), -np.log1p(-p))
    clip = np.where(y == 1, -np.log(clipped), -np.log1p(-clipped))
    return (m, naive, clip, -log_expit(m),
            np.logaddexp(np.zeros_like(m), -m), -s * expit(-m),
            p - y.astype(x.dtype))

def agreement(a, b, dtype):
    tiny = float(np.nextafter(dtype(0), dtype(1)))
    return np.isfinite(a) & (np.abs(a.astype(float) - b)
        <= 8 * np.finfo(dtype).eps * np.abs(b) + 2 * tiny)

print(sys.version.split()[0], np.__version__, scipy.__version__)
grid = np.unique(np.r_[-np.arange(0, 100.5, .5),
                       np.arange(0, 100.5, .5),
                       -np.arange(110, 1001, 10),
                       np.arange(110, 1001, 10)])
for dtype in (np.float32, np.float64):
    x = np.tile(grid.astype(dtype), 2)
    y = np.repeat([0, 1], len(grid))
    m, n, c, a, b, g, ng = methods(x, y)
    refs = np.array([oracle(v) for v in m])
    ref = refs[:, 0]
    gr = -(2 * y - 1) * refs[:, 1]
    print(dtype.__name__, "observations", len(m),
          "agree stable log", sum(agreement(a, ref, dtype)),
          "logaddexp", sum(agreement(b, ref, dtype)),
          "stable derivative", sum(agreement(g, gr, dtype)),
          "naive agree", sum(agreement(n, ref, dtype)),
          "clipped agree", sum(agreement(c, ref, dtype)),
          "naive derivative agree", sum(agreement(ng, gr, dtype)))
    half_subnormal = float(np.nextafter(dtype(0), dtype(1))) / 2.0
    print("naive infinite", sum(~np.isfinite(n)),
          "avoidable zero", sum((n == 0) & (ref > half_subnormal)),
          "stable zero", sum((a == 0) & (ref > half_subnormal)),
          "naive grad avoidable zero", sum((ng == 0) & (np.abs(gr) > half_subnormal)))
    moderate = np.abs(x) <= 3
    assert np.allclose(n[moderate], ref[moderate],
                       rtol=64 * np.finfo(dtype).eps, atol=0)
    assert agreement(a, ref, dtype).all()
    assert agreement(b, ref, dtype).all()
    g2 = (-(2 * y - 1).astype(dtype) * np.exp(-np.maximum(m, dtype(0)))
          / (1 + np.exp(-np.abs(m))))
    print("moderate controls", sum(moderate),
          "branched derivative agree", sum(agreement(g2, gr, dtype)))
    assert agreement(g2, gr, dtype).all()
    assert np.isfinite(a).all() and np.isfinite(b).all()
    rng = np.random.default_rng(20261230)
    N = 1000
    outcomes = []
    for _ in range(100):
        yy = rng.integers(0, 2, N)
        sign = 2 * yy - 1
        correct = np.ones(N)
        correct[rng.choice(N, 10, replace=False)] = -1
        am = correct * rng.uniform(.3, 1.3, N)
        u = rng.uniform(.8, 1.2, N)
        va = methods((sign * am).astype(dtype), yy)
        for k in (20, 40, 80, 120, 200, 1000):
            vb = methods((sign * correct * k * u).astype(dtype), yy)
            assert np.array_equal(sign * am > 0, sign * correct * k * u > 0)
            assert ((sign * am > 0) == yy).sum() == 990
            ma, mb = va[3].mean(dtype=np.float64), vb[3].mean(dtype=np.float64)
            ca, cb = va[2].mean(dtype=np.float64), vb[2].mean(dtype=np.float64)
            outcomes.append((k, ma, mb, ca, cb, ma < mb and ca > cb,
                             np.isfinite(vb[1]).all()))
    ar = np.array(outcomes, dtype=float)
    for k in (20, 40, 80, 120, 200, 1000):
        r = ar[ar[:, 0] == k]
        print("scale", k, "means", *(f"{q:.7f}" for q in r[:, 1:5].mean(axis=0)),
              "reversals", int(r[:, 5].sum()), "naive finite trials", int(r[:, 6].sum()))
```

Executed successfully: all assertions passed, including 52 moderate-logit controls and 1,200 paired model comparisons.

## Interpretation and limitations

For unbounded binary cross-entropy with logits available, direct evaluation preserves the confidence penalty. Explicitly report deliberate clipping. Synthetic predictions do not establish frequency of ranking reversal in actual trained classifiers. Float16, accelerators, sample weights and multiclass objectives were not evaluated.

References: [SciPy log_expit](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_expit.html), [NumPy logaddexp](https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html). Independent research, no upstream submission, merge, endorsement or library defect claimed.
