# Cosine schedule precision near the end of decay

Independent numerical review, December 31, 2026. This is a reproducibility note, not an upstream submission, merge, affiliation, or peer-reviewed paper. Credit for the original float16 report and candidate fix belongs to their respective upstream authors.

## Question

[Optax #1956](https://github.com/google-deepmind/optax/issues/1956) and [PR #1957](https://github.com/google-deepmind/optax/pull/1957) address an intermediate overflow in float16 cosine-decay schedules. The candidate promotes the phase calculation but deliberately preserves the other dtypes. Rather than repeating the author's exhaustive default-exponent sweep, this study examines the tail of non-default exponents, the floor, and rounding across four input dtypes. Is the half-angle identity based on the remaining fraction useful as an independent numerical comparison?

## Reproduction boundary

Python 3.12.16, JAX/JAXLIB 0.12.2 CPU, Optax 0.2.9, NumPy 2.6.0; JAX x64 disabled. The actual function definitions were extracted via Python AST from pinned `optax/schedules/_schedule.py` at base [ca1031f](https://github.com/google-deepmind/optax/blob/ca1031f592deb4cd8ba51fe73c880c1965e1cb7e/optax/schedules/_schedule.py) and [candidate 38d03d4](https://github.com/google-deepmind/optax/blob/38d03d40c8b60d8fa53d76a6c68afb88e5e1e1cf/optax/schedules/_schedule.py). Their bodies are evaluated against the same installed JAX dependency, not full builds. The experimental comparator computes the remaining fraction in float32, uses sine squared, applies the exponent and alpha before casting once to the candidate's output dtype. It is an investigation, not a recommendation to change all supported dtypes.

128 configurations = four input types × four lengths × two alpha values × four exponents. For each length 1,024/32,768/60,000/80,000, sample a uniform 513-point grid and densely sample the last 256 steps through 32 steps after completion; restrict float16 steps to finite range, deduplicate after conversion to the input dtype. Reference values use **the represented counts**, not their ideal unrounded integer values. Alpha = 0 or .02, exponent = .25/.5/1/2, initial value = 1. Float64 NumPy reference uses the remaining-fraction identity. Independent 64-digit Decimal cosine series agrees with the float64 reference on 376 controls to max absolute 2.22e-16.

80,000 reference points per run, 480,000 outputs across three methods and eager/JIT, with 240,000 eager/JIT NaN-mask comparisons. Both complete runs produced byte-identical aggregate JSON. No actual training, accelerator, full suite, or upstream review was performed.

## Results

JIT totals (one run). "Early floor" means a finite result at or below the rounded minimum in the last 5% of decay while the correctly rounded reference is still above it. "Max error" is absolute difference from the float64 reference on finite outputs only.

| Input | Points | Base finite | PR finite | Experimental finite | PR early floor | Experimental early floor | PR max error | Experimental max error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| float16 | 18112 | 10584 | 18112 | 18112 | 0 | 0 | 0.000761886 | 0.000244101 |
| bfloat16 | 11936 | 11936 | 11936 | 11936 | 108 | 0 | 0.171223 | 0.00195284 |
| float32 | 25376 | 25376 | 25376 | 25376 | 148 | 66 | 0.0108540 | 2.14071e-7 |
| int32 | 24576 | 24576 | 24576 | 24576 | 148 | 66 | 0.0108540 | 2.65326e-7 |

* The existing float16 fix restored all 7,528 nonfinite outputs on this grid; 18,112/18,112 finite in both eager and JIT. It corrects the original report (step 24,576 of 32,768: reference 0.1464466094, base NaN, candidate 0.146484375).
* With exponent 0.25, bfloat16 count 32,256 at decay length 32,768 produced zero on both pinned functions, vs the high-precision value 0.15665640275. The comparator eliminated all 108 early-floor observations across the tested bfloat16 grid. This is distinct from the float16 overflow addressed by the PR.
* Float32 at 79,994/80,000 with exponent .25 also gives zero on both pinned functions while the Decimal oracle gives 0.0108540188.
* The comparator reduces, but does not eliminate, float32 and int32 early-floor observations. Float32 arithmetic and nonzero alpha rounding remain limitations. No monotonicity violations (strict upward differences) were observed among consecutive sampled values in any method/mode; NaN-adjacent differences are excluded by the comparison.
* A finite float16 count cannot represent the full 80,000-step endpoint, so that configuration only assesses finite counts below completion. Quantization from representing the original count in bf16/float16 is a separate error source and is intentionally not attributed to the schedule.

## Reproduce

Use a disposable checkout, and save the exact source files:
```sh
git init optax-cosine-study
cd optax-cosine-study
git fetch --depth=1 https://github.com/google-deepmind/optax.git ca1031f592deb4cd8ba51fe73c880c1965e1cb7e 38d03d40c8b60d8fa53d76a6c68afb88e5e1e1cf
git show ca1031f592deb4cd8ba51fe73c880c1965e1cb7e:optax/schedules/_schedule.py > base.py
git show 38d03d40c8b60d8fa53d76a6c68afb88e5e1e1cf:optax/schedules/_schedule.py > candidate.py
python3 -m venv venv
venv/bin/pip install 'jax[cpu]==0.12.2' 'optax==0.2.9' 'numpy==2.6.0'
```

Save the following as bench.py:
```python
import ast, json, numpy as np, jax, jax.numpy as jnp, optax
from types import SimpleNamespace
from pathlib import Path
jax.config.update('jax_enable_x64', False)
def pinned(path):
    node=next(x for x in ast.parse(Path(path).read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='cosine_decay_schedule')
    ns={'jax':jax,'jnp':jnp,'base':SimpleNamespace(Schedule=object)}
    exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),ns)
    return ns[node.name]
fns={'base':pinned('base.py'),'pr':pinned('candidate.py')}
def stable(d, a, p, dtype):
    # Experimental comparison, not a PR. Compute remaining fraction and apply
    # exponent/floor before rounding to the comparison's final output dtype.
    def fn(count):
        t=jnp.minimum(count.astype(jnp.float32),float(d))
        remain=(float(d)-t)/float(d)
        term=jnp.sin(jnp.pi/2*remain)**2
        val=(1-a)*term**p+a
        return val.astype(dtype)
    return fn
results={}
checks=0
lengths=(1024,32768,60000,80000)
for typ in (jnp.float16,jnp.bfloat16,jnp.float32,jnp.int32):
    name=typ.__name__; results[name]={}
    for d in lengths:
        # Uniform grid plus dense near-end grid, cast inputs first; reference
        # deliberately uses represented counts, not ideal integer counts.
        ideal=np.r_[np.linspace(0,min(d*1.125,65000) if name=='float16' else d*1.125,513),np.arange(max(0,d-256),min(d+33,65001) if name=='float16' else d+33)]
        inp=jnp.unique(jnp.asarray(ideal,dtype=typ))
        represented=np.asarray(inp,dtype=np.float64)
        tail=(represented<d)&(represented>=d*.95)
        rem=(d-np.minimum(represented,d))/d
        for a in (0.,.02):
            for p in (.25,.5,1.,2.):
                ref=a+(1-a)*np.sin(np.pi/2*rem)**(2*p)
                key=f'{d}/{a}/{p}'; row={'n':len(ref),'tail':int(tail.sum())}
                output_dtype=fns['pr'](1.,d,a,p)(inp).dtype
                assert len(ref)>0 and np.all(np.diff(ref)<=1e-14)
                checks+=len(ref)
                for meth,fn in {**{k:f(1.,d,a,p) for k,f in fns.items()},'stable':stable(d,a,p,output_dtype)}.items():
                    x=np.asarray(fn(inp),dtype=np.float64)
                    y=np.asarray(jax.jit(fn)(inp),dtype=np.float64)
                    for mode,v in [('eager',x),('jit',y)]:
                        finite=np.isfinite(v); valid=finite&tail
                        oracle_floor=float(np.asarray(jnp.asarray(a,dtype=output_dtype),dtype=np.float64))
                        rr=np.asarray(jnp.asarray(ref,dtype=output_dtype),dtype=np.float64)
                        premature=valid&(v<=oracle_floor)&(rr>oracle_floor)
                        row[meth+'_'+mode]={
                            'finite':int(finite.sum()),'n':len(ref),
                            'max_abs':float(np.max(np.abs(v[finite]-ref[finite]))) if finite.any() else None,
                            'tail_max_abs':float(np.max(np.abs(v[valid]-ref[valid]))) if valid.any() else None,
                            'premature_floor':int(premature.sum()),
                            'monotone_violations':int(np.sum(np.diff(v)>0)),
                            'exact_rounded':int(np.sum(v==rr)),
                        }
                        assert len(v)==len(ref)
                        checks+=len(v)
                    assert np.array_equal(np.isnan(x),np.isnan(y))
                    checks+=len(x)
                    if meth=='stable':
                        assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
                results[name][key]=row
print(json.dumps({'versions':{'jax':jax.__version__,'optax':optax.__version__,'numpy':np.__version__},'checks':checks,'results':results},sort_keys=True))
```

Save the independent numerical control as oracle.py:
```python
import ast, math, numpy as np, jax,jax.numpy as jnp
from decimal import Decimal,localcontext
from pathlib import Path
from types import SimpleNamespace
jax.config.update('jax_enable_x64',False)
# Independent high precision cosine series (not the stable sine identity).
pi=Decimal('3.141592653589793238462643383279502884197169399375105820974944592')
def oracle(t,d,a,p):
 with localcontext() as ctx:
  ctx.prec=64
  if t>=d:return float(a)
  x=pi*Decimal(t)/Decimal(d)
  term=Decimal(1); cos=term
  for k in range(1,65):
   term *= -x*x/Decimal((2*k-1)*2*k);cos+=term
  z=(1+cos)/2
  return float(Decimal(str(a))+(1-Decimal(str(a)))*z**Decimal(str(p)))
checks=0
err=0.
for d in [1024,32768,60000,80000]:
 for t in sorted(set([0,1,d//4,d//2,d*3//4,d-256,d-128,d-16,d-2,d-1,d,d+1])):
  for p in [.25,.5,1.,2.]:
   for a in [0.,.02]:
    v=oracle(t,d,a,p); r=a+(1-a)*math.sin(math.pi/2*(d-min(t,d))/d)**(2*p)
    err=max(err,abs(v-r));assert abs(v-r)<5e-15;checks+=1
print('decimal oracle controls',checks,'max absolute difference',err)
for path in ['base.py','candidate.py']:
 node=next(x for x in ast.parse(Path(path).read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='cosine_decay_schedule')
 ns={'jax':jax,'jnp':jnp,'base':SimpleNamespace(Schedule=object)}
 exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),ns)
 fn=ns['cosine_decay_schedule']
 for typ,d,steps in [(jnp.bfloat16,32768,[32256,32512,32640,32768]),(jnp.float32,80000,[79994,79998,79999,80000]),(jnp.float16,32768,[0,16384,24576,32768])]:
  inp=jnp.asarray(steps,dtype=typ);p=.25 if typ!=jnp.float16 else 1.
  ref=[oracle(int(t),d,0.,p) for t in np.asarray(inp,dtype=float)]
  v=np.asarray(jax.jit(fn(1.,d,0.,p))(inp),dtype=float)
  print(path,typ.__name__,d,steps,'value',v.tolist(),'oracle',ref)
```

```sh
JAX_PLATFORMS=cpu venv/bin/python bench.py > result.json
JAX_PLATFORMS=cpu venv/bin/python bench.py > repeat.json
cmp result.json repeat.json
JAX_PLATFORMS=cpu venv/bin/python oracle.py
```

## Limitations

This bounded synthetic study covers nonnegative represented counts, initial value 1, Python scalar alpha/exponent, CPU JAX, and four lengths. No claims about arbitrary schedule types, mixed array parameter dtypes, gradients, GPU/TPU, negative counts, huge int64 steps, or full training. The alternative changes intermediate rounding behavior and would require compatibility and full upstream test assessment before any implementation decision. The existing PR remains the original author's work.