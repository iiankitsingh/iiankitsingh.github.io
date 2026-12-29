# Quadratic small-root accuracy across NumPy polynomial APIs

December 30, 2026 (IST). Independent replication of [NumPy #33768](https://github.com/numpy/numpy/issues/33768), reported by [11350613](https://github.com/11350613). The existing issue reports substantial relative error in the small root of a quadratic. This study compares actual public APIs across two released versions; no upstream submission or original discovery is claimed.

## Method

Quadratics are a x² + b x + c with a > 0, c < 0, so the real roots have opposite signs. The numerically stable quadratic reference computes q = −(b + sign(b)√(b² − 4ac))/2, then the roots q/a and c/q. This avoids subtracting nearly equal terms to obtain the small root. The reference uses 100-digit Decimal arithmetic on the exact represented binary64 coefficients before rounding the roots to binary64. A separate binary64 implementation of that formula is a diagnostic only.

Three positive leading coefficients, three negative constant coefficients, ten magnitudes of b (from 1 through 2⁴⁰, including 4×10⁷), two signs of b and three common dyadic coefficient scales give 540 distinct inputs per environment. Compare roots sorted by magnitude using a 1e-8 relative tolerance for each root. Each of four methods evaluates all 540 inputs in both NumPy 2.3.5 and 2.5.5 (4,320 root-pair evaluations across the two versions). Python 3.12.16, Linux x86-64. Two replays per environment gave byte-identical JSON, and aggregate results were identical across versions apart from version labels.

## Results (per version)

| Method | Root pairs | Small root within tolerance | Large root within tolerance | Incorrect zero small root |
|---|---:|---:|---:|---:|
| Polynomial.roots | 540 | 330 | 540 | 174 |
| polynomial.polyroots | 540 | 330 | 540 | 174 |
| numpy.roots | 540 | 540 | 540 | 0 |
| Stable quadratic formula | 540 | 540 | 540 | 0 |

Both polynomial-package entry points exhibit 210 small-root discrepancies per version. Their maximum relative small-root error is 1, while every large root matches the reference. The legacy roots API and stable formula both have maximum observed relative errors below 2.2e-16 for either root. These two polynomial APIs are related and should not be treated as independent algorithms.

The original example (coefficients -1, -4e7, 1) returns -2.9802322387695312e-08 for the small root from the polynomial-package entries, versus -2.4999999999999986e-08 from the reference (19.2093% relative error). The legacy API and the stable formula return -2.4999999999999982e-08. All 54 cases at |b|=2²⁸ except six miss the tolerance; 48 return an incorrect zero. At |b|=2³² and 2⁴⁰ every small root from the polynomial-package entries is zero.

This provides a practical comparison for the bounded, real, opposite-sign quadratic cases studied. It does not establish that a general polynomial algorithm should be replaced, that numpy.roots is uniformly more accurate, or that the binary64 diagnostic is safe near overflow or underflow. Complex, repeated, same-sign and higher-degree roots, alternate BLAS implementations and current development source were not tested.

## Reproduce

Use Python 3.12 with NumPy 2.3.5 and 2.5.5 in isolated environments. Save as `audit.py` and run twice in each environment. Only synthetic coefficients are used.

```python
import json, platform
from decimal import Decimal, localcontext
import numpy as np
from numpy.polynomial import Polynomial, polynomial

def reference(c,b,a):
    # Exact decimal conversion of the actual represented binary64 inputs.
    with localcontext() as ctx:
        ctx.prec=100
        C,B,A=map(lambda x:Decimal.from_float(float(x)),(c,b,a))
        d=(B*B-4*A*C).sqrt()
        q=-(B+(d if B>=0 else -d))/2
        return np.array(sorted([float(q/A),float(C/q)],key=abs))
def stable_binary64(c,b,a):
    # All test coefficients are deliberately bounded to avoid overflow.
    d=np.sqrt(b*b-4*a*c)
    q=-.5*(b+np.copysign(d,b))
    return np.array(sorted([q/a,c/q],key=abs))
def ordered(x):
    return np.array(sorted(x,key=abs))
rows=[]
for a in [.25,1.,4.]:
    for c in [-.25,-1.,-4.]:
        for magnitude in [1.,16.,256.,65536.,2.**20,2.**24,4e7,2.**28,2.**32,2.**40]:
            for sign in [-1,1]:
                for scale in [2.**-20,1.,2.**20]:
                    coeff=np.array([c,sign*magnitude,a])*scale
                    ref=reference(*coeff)
                    for name, roots in [
                        ("Polynomial",Polynomial(coeff).roots()),
                        ("polyroots",polynomial.polyroots(coeff)),
                        ("roots",np.roots(coeff[::-1])),
                        ("stable_quadratic",stable_binary64(*coeff)),
                    ]:
                        roots=ordered(roots)
                        err=np.abs((roots-ref)/ref)
                        rows.append(dict(a=a,c=c,b=sign*magnitude,scale=scale,name=name,
                            small=float(roots[0]),large=float(roots[1]),expected=float(ref[0]),
                            small_rel=float(err[0]),large_rel=float(err[1])))
def summarize(rows):
    return dict(n=len(rows),
        small_le_1e8=sum(r["small_rel"]<=1e-8 for r in rows),
        large_le_1e8=sum(r["large_rel"]<=1e-8 for r in rows),
        zero_small=sum(r["small"]==0 for r in rows),
        max_small_rel=max(r["small_rel"] for r in rows),
        max_large_rel=max(r["large_rel"] for r in rows))
out=dict(python=platform.python_version(),arch=platform.machine(),numpy=np.__version__,
    summary={name:summarize([r for r in rows if r["name"]==name])
             for name in ["Polynomial","polyroots","roots","stable_quadratic"]},
    by_magnitude={str(m):summarize([r for r in rows if r["name"]=="Polynomial" and abs(r["b"])==m])
                  for m in sorted({abs(r["b"]) for r in rows})},
    example=[r for r in rows if r["a"]==1 and r["c"]==-1 and r["b"]==-4e7 and r["scale"]==1])
print(json.dumps(out,indent=2,sort_keys=True))

```
