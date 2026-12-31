# Optax power iteration mixed precision and complex initialization

**Independent numerical validation, 31 December 2026.** Not an upstream PR submission, merge, official review or endorsement.

[Optax issue #1973](https://github.com/google-deepmind/optax/issues/1973) and [existing PR #1974](https://github.com/google-deepmind/optax/pull/1974), credited to Tejas7007, address starting-vector dtype promotion and complex random initialization. The proposal was open when inspected.

Pinned base `ca1031f592deb4cd8ba51fe73c880c1965e1cb7e`; proposal head `1057f3059876cf9ba268bf91e3bada519fa69a9b`.

## Methods

Actual JAX 0.12.2, jaxlib 0.12.2, Optax 0.2.9, NumPy 2.6.0, CPU, Python 3.12.16. Load the exact public linear-algebra modules from both pinned revisions into separate Python module namespaces using the installed package dependencies. The entry point is JIT compiled; this does **not** constitute a full source checkout install or upstream CI run.

Three deterministic positive-definite two-by-two matrices for each real/complex dtype, with distinct and well-separated dominant eigenvalues. Four initial vectors per matrix and starting dtype, including integer magnitudes up to 30,000; also four random keys when no vector is supplied. Matrix dtypes float16, bfloat16, float32 and complex64, plus float64 and complex128 in 64-bit mode. Starting dtypes cover real/complex floating point and integer combinations, plus omitted vector, both 64-bit modes.

For each returned result compare to independent NumPy Hermitian eigenvalues on the stored input values, verify finite eigenpair, unit vector norm, dominant eigenvalue agreement and eigenpair residual. Tolerances are 0.035 for bfloat16 output, 0.007 for float16 output, 2e-5 otherwise; eigenvalue and residual tolerance scales by the positive dominant reference eigenvalue. These tolerance bands are an engineering grid, not claims of optimal precision.

## Results

| Mode | Source | Fixtures | Returned and passed all four checks | Rejected |
|---|---|---:|---:|---:|
| 64-bit off | Pinned base | 336 | 216 | 120 |
| 64-bit off | Existing proposal | 336 | 336 | 0 |
| 64-bit on | Pinned base | 720 | 420 | 300 |
| 64-bit on | Existing proposal | 720 | 720 | 0 |
| Both | Pinned base | 1,056 | 636 | 420 |
| Both | Existing proposal | 1,056 | 1,056 | 0 |

**2,112 JIT evaluations per complete run**, 6,768 individual numerical checks across the 1,692 returned results; two identical complete runs in both configurations. All 636 baseline successes remain successful, and all 420 previous rejections return valid eigenpairs in this grid. Baseline rejections include mixed floating-point loop carry dtypes, real/integer starts with complex matrices, and random sampling for complex matrices. No newly returned eigenpair failed the selected finite, norm, eigenvalue or residual criteria.

The additional cases distinguish a dtype-compatible return from numerical correctness. They provide independent evidence that the already proposed initialization change addresses the observed mixed-precision and complex failure modes.

## Limitations

Only dense 2x2 positive-definite matrices, selected starts, CPU JIT and fixed numerical thresholds. No callable/tree path, general non-Hermitian eigenproblems, negative dominant eigenvalues, repeated eigenvalues, exactly orthogonal or zero starts, differentiation, accelerator coverage, precision/bandwidth benchmarks or full Optax tests. Different input precision can change stored matrices, hence the reference uses actual stored values. The public proposal belongs to its original author; no duplicate PR or review was submitted.

## Replay

```sh
git init
git fetch --depth=1 --filter=blob:none https://github.com/google-deepmind/optax.git refs/pull/1974/head:refs/remotes/review/pr ca1031f592deb4cd8ba51fe73c880c1965e1cb7e
python -m venv .venv
.venv/bin/pip install 'jax[cpu]==0.12.2' optax==0.2.9 numpy==2.6.0
# Save the Python block below as study.py.
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
JAX_ENABLE_X64=0 .venv/bin/python study.py > off1.txt
JAX_ENABLE_X64=0 .venv/bin/python study.py > off2.txt
diff -u off1.txt off2.txt
JAX_ENABLE_X64=1 .venv/bin/python study.py > on1.txt
JAX_ENABLE_X64=1 .venv/bin/python study.py > on2.txt
diff -u on1.txt on2.txt
```

```python
import collections
import os
import subprocess
import types
import numpy as np
import jax
import jax.numpy as jnp
import optax
BASE="ca1031f592deb4cd8ba51fe73c880c1965e1cb7e"
HEAD="1057f3059876cf9ba268bf91e3bada519fa69a9b"
def load(rev):
    src=subprocess.check_output(["git","show",f"{rev}:optax/_src/linear_algebra.py"],text=True)
    mod=types.ModuleType("source_"+rev[:7])
    exec(compile(src,f"<{rev}>","exec"),vars(mod))
    return mod.power_iteration
base=load(BASE); head=load(HEAD)
x64=jax.config.jax_enable_x64
matrix_types=[jnp.float16,jnp.bfloat16,jnp.float32,jnp.complex64]
if x64:matrix_types.extend([jnp.float64,jnp.complex128])
start_types=[None,jnp.float16,jnp.bfloat16,jnp.float32,jnp.int16,jnp.int32,jnp.complex64]
if x64:start_types.extend([jnp.float64,jnp.int64,jnp.complex128])
def label(dt):return "random" if dt is None else jnp.dtype(dt).name
def mats(complex_):
    # Positive definite, with well-separated largest eigenvalue.
    if complex_:
        return [np.array([[4,1j],[-1j,2]],complex),
                np.array([[5,1+1j],[1-1j,2]],complex),
                np.array([[2,-.5j],[.5j,1]],complex)]
    return [np.array([[4,1],[1,2]],float),
            np.array([[5,1.5],[1.5,2]],float),
            np.array([[2,-.5],[-.5,1]],float)]
def starts(dt):
    if dt is None:return [None]*4
    if jnp.issubdtype(dt,jnp.integer):
        return [jnp.array(x,dtype=dt) for x in ([1,2],[2,-1],[1000,2000],[30000,15000])]
    if jnp.issubdtype(dt,jnp.complexfloating):
        return [jnp.array(x,dtype=dt) for x in ([1+1j,2],[2,-1j],[4-2j,1],[1,1+2j])]
    return [jnp.array(x,dtype=dt) for x in ([1,2],[2,-1],[100,200],[1,.5])]
def checks(a,ev,v):
    A=np.asarray(a,dtype=np.complex128)
    ee=complex(np.asarray(ev))
    vv=np.asarray(v,dtype=np.complex128)
    ref=np.linalg.eigvalsh(A)[-1]
    dtype=str(np.asarray(v).dtype)
    error_tol=.035 if dtype=="bfloat16" else (.007 if dtype=="float16" else 2e-5)
    num_ok=np.isfinite(ee) and np.all(np.isfinite(vv))
    if not num_ok:return False,False,False,False
    norm_ok=abs(np.linalg.norm(vv)-1.)<=error_tol
    eig_ok=abs(ee-ref)<=error_tol*ref
    residual_ok=np.linalg.norm(A@vv-ee*vv)<=error_tol*ref
    return bool(num_ok),bool(norm_ok),bool(eig_ok),bool(residual_ok)
counts=collections.Counter()
examples={}
for method,fun in [("base",base),("pr",head)]:
    f=jax.jit(fun)
    for md in matrix_types:
        for sd in start_types:
            k=(method,label(md),label(sd))
            for jj,A in enumerate(mats(jnp.issubdtype(md,jnp.complexfloating))):
                a=jnp.asarray(A,dtype=md)
                for ii,v in enumerate(starts(sd)):
                    counts[k+("total",)]+=1
                    try:
                        eig,vec=f(a,v0=v, key=jax.random.PRNGKey(ii))
                        st=checks(a,eig,vec)
                        counts[k+("returned",)]+=1
                        for name,ok in zip(("finite","unit","eigenvalue","residual"),st):
                            counts[k+(name,)]+=int(ok)
                        counts[k+("all",)]+=int(all(st))
                        if not all(st):examples.setdefault(k,[jj,ii,"numeric",str(np.asarray(eig)),str(np.asarray(vec)),st])
                    except (TypeError,ValueError) as ex:
                        counts[k+("rejected",)]+=1
                        examples.setdefault(k,[jj,ii,type(ex).__name__,str(ex).splitlines()[0]])
    jax.clear_caches()
print("versions",jax.__version__,optax.__version__,np.__version__,"x64",x64)
print("columns: total returned rejected finite unit eigenvalue residual all")
for k in sorted({k[:-1] for k in counts}):
    vals=[counts[k+(name,)] for name in ("total","returned","rejected","finite","unit","eigenvalue","residual","all")]
    assert vals[0]==vals[1]+vals[2]
    print(*k,*vals)
    if k in examples:print("example",*k,examples[k])
for method in ("base","pr"):
    print("TOTAL",method,*[sum(v for k,v in counts.items() if k[0]==method and k[-1]==name) for name in ("total","returned","rejected","finite","unit","eigenvalue","residual","all")])
```

Sources: linked issue and PR, their pinned public code revisions, [NumPy eigvalsh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html), [JAX while_loop](https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html).
