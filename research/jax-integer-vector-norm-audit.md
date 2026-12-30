# JAX integer-input vector norm audit

December 30, 2026 (IST). Independent CPU replication of [JAX #43813](https://github.com/jax-ml/jax/issues/43813), reported by [Lukelaitw](https://github.com/Lukelaitw), who stated an intention to submit a fix. The report identifies incorrect integer-input norms. This is an independent numeric study, not a new discovery or upstream submission.

## Method

The reference converts each integer to a Python integer before taking its magnitude (so the most-negative signed value can be represented correctly) and computes the norm by a scaled sum of powers. For finite positive order p, let m be the largest magnitude: norm = m × (sum((|x_i|/m)^p))^(1/p). Orders +∞ and −∞ use the maximum and minimum magnitude directly. All tested vectors contain nonzero entries.

Six integer dtypes (signed and unsigned 8-, 16- and 32-bit), four three-element vectors per dtype (including extrema), five orders (1, 2, 3, +∞, −∞), eager and JIT execution, and both JAX x64 modes give 480 scalar norm comparisons. Each batch is also explicitly cast to float32 in default mode or float64 in x64 mode before applying the public vector_norm function. This is a diagnostic, not a source change. Relative and absolute tolerances are 2e-6 in default mode and 1e-12 in x64 mode.

Environment: JAX/jaxlib 0.12.2, NumPy 2.5.5, Python 3.12.16, Linux x86-64 CPU. Both runs produced identical aggregate JSON.

## Results

| Norm order | Values | Integer input matching | Explicit floating-point input matching |
|---|---:|---:|---:|
| 1 | 96 | 78 | 96 |
| 2 | 96 | 44 | 96 |
| 3 | 96 | 0 | 96 |
| +∞ | 96 | 86 | 96 |
| −∞ | 96 | 84 | 96 |
| **Total** | **480** | **292** | **480** |

188 values disagree with the reference, all finite. Default x64-disabled mode has 144/240 matches; x64-enabled mode has 148/240. Eager and compiled execution each have 146/240 matches. All six integer dtypes exhibit failures. Order 3 fails in all 96 cases. For int32 [3,4,0] at order 3, the existing implementation returns 1 rather than approximately 4.497941445275415. Every explicit floating-point diagnostic matches within its configured tolerance.

The result extends the issue to multiple integer widths, signed minima, several norm orders, both precision modes and compiled execution. It does not test arbitrary real-valued orders, 64-bit integer extrema, huge vectors, non-CPU backends, current development source or a proposed patch. The explicit casting diagnostic is appropriate for these bounded 32-bit input fixtures, not a guarantee of exact representation for every integer or of immunity to floating-point overflow in general.

## Reproduce

Save as `audit.py` and run `JAX_PLATFORMS=cpu python audit.py` twice in an isolated environment with the versions listed above. Only synthetic arrays are used.

```python
import json, platform, math
import numpy as np
import jax
import jax.numpy as jnp

def oracle(row,order):
    magnitudes=[abs(int(x)) for x in row]
    if order==math.inf:return float(max(magnitudes))
    if order==-math.inf:return float(min(magnitudes))
    m=max(magnitudes)
    return m*sum((x/m)**order for x in magnitudes)**(1/order)

rows=[]
for x64 in [False,True]:
    jax.config.update("jax_enable_x64",x64)
    for dtype in [np.int8,np.uint8,np.int16,np.uint16,np.int32,np.uint32]:
        info=np.iinfo(dtype)
        vals=np.asarray([[3,4,0],[info.max,info.max,1],
                         [info.min,info.max,2],[max(info.min,-17),15,2]],dtype=dtype)
        x=jnp.asarray(vals)
        fx=x.astype(jnp.float64 if x64 else jnp.float32)
        for order in [1,2,3,math.inf,-math.inf]:
            reference=np.array([oracle(v,order) for v in vals])
            tol=1e-12 if x64 else 2e-6
            for compiled in [False,True]:
                def f(a):
                    return jnp.linalg.vector_norm(a,axis=-1,ord=order)
                call=jax.jit(f) if compiled else f
                # Each call returns one norm per fixture.
                observed=np.asarray(call(x))
                diagnostic=np.asarray(call(fx))
                ok=np.isclose(observed,reference,rtol=tol,atol=tol)
                dc=np.isclose(diagnostic,reference,rtol=tol,atol=tol)
                rows.append(dict(x64=x64,dtype=np.dtype(dtype).name,order=str(order),jit=compiled,
                                 n=len(vals),correct=int(ok.sum()),diagnostic=int(dc.sum()),
                                 nonfinite=int((~np.isfinite(observed)).sum()),
                                 reference=reference.tolist(),
                                 observed=[float(v) if np.isfinite(v) else None for v in observed]))
def summary(rs):
    return dict(n=sum(r["n"] for r in rs),correct=sum(r["correct"] for r in rs),
                diagnostic=sum(r["diagnostic"] for r in rs),nonfinite=sum(r["nonfinite"] for r in rs))
out=dict(python=platform.python_version(),arch=platform.machine(),jax=jax.__version__,
         jaxlib=jax.lib.__version__,numpy=np.__version__,
         total=summary(rows),by_mode={str(v):summary([r for r in rows if r["x64"]==v]) for v in [False,True]},
         by_jit={str(v):summary([r for r in rows if r["jit"]==v]) for v in [False,True]},
         by_order={str(o):summary([r for r in rows if r["order"]==str(o)]) for o in [1,2,3,math.inf,-math.inf]},
         by_dtype={t:summary([r for r in rows if r["dtype"]==t]) for t in sorted({r["dtype"] for r in rows})},
         example=next(r for r in rows if r["dtype"]=="int32" and r["order"]=="3" and not r["x64"] and not r["jit"]))
print(json.dumps(out,indent=2,sort_keys=True))

```
