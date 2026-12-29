# Low-precision KL divergence: independent reproduction of the Optax broadcast-gradient fix

**29 December 2026 · Independent technical validation · Not peer reviewed**

This note records a CPU reproduction prepared with automated coding assistance for this portfolio. It is not an upstream patch, claim of original discovery, maintainer endorsement of this note, or merged contribution by the portfolio owner.

## Question and attribution

[Optax issue #1914](https://github.com/google-deepmind/optax/issues/1914) concerns KL divergence computed from low-precision logits. Two existing patches improve internal precision. [PR #1915](https://github.com/google-deepmind/optax/pull/1915), authored by rinnegannn, casts before broadcasting; [PR #1916](https://github.com/google-deepmind/optax/pull/1916), authored by Ayushdevo, casts after broadcasting. CAOShurong previously identified the broadcast-gradient rounding issue, and selamw1 approved the updated #1915 following further tests. This work independently reproduces that result and credits the original contributors.

## Study design

The exact fetched classification modules were executed with Optax 0.2.9, JAX 0.12.2, NumPy 2.3.5, Python 3.12 on CPU. Each version was evaluated against its own float32 calculation rounded once to the public dtype and against an independently implemented NumPy float64 KL calculation with analytic derivatives. The same seeded synthetic inputs were used for every revision.

144 configurations per revision: two dtypes (float16 and bfloat16), three layouts (equal batch shapes, shared logits, shared target logits), eager/JIT execution, masked/unmasked values, six random draws. Each test compares an entire loss vector and the two gradient arrays. The objective for gradients is the sum of per-row losses with unit cotangents. All masks retain at least one class.

| Check | Base | #1915 | #1916 |
|---|---:|---:|---:|
| Loss-vector matches to rounded float32 | 7/144 | 144/144 | 144/144 |
| Whole logits-gradient array matches | 0/144 | 144/144 | 96/144 |
| Whole target-gradient array matches | 0/144 | 144/144 | 96/144 |
| Gradient elements matching rounded float32 | 22,048/67,584 | 67,584/67,584 | 65,374/67,584 |
| Absolute gradient error sum vs binary64 oracle | 7.56121 | 1.88276 | 2.27076 |
| Shape or dtype failures | 0 | 0 | 0 |

The comparison supports casting both inputs before broadcasting. This allows the broadcast-axis gradient reduction to be accumulated in float32 before rounding to the low-precision input dtype. #1916 still improves the unbroadcast case, but differs from the once-rounded float32 reference in 2,210 gradient elements across shared-input fixtures. #1915 matched the reference exactly in this CPU sample; this does not imply bitwise agreement on all devices or fixtures.

## Reproduction

Save the upstream source files as `base.py`, `pr1915.py`, and `pr1916.py`, respectively:

- [base at 9d623dd](https://github.com/google-deepmind/optax/blob/9d623dd4ed6d4a7d92814f5b4b0b7213da1eb230/optax/losses/_classification.py) (Git blob eec7e93e21babb297f91bc3bb29af961380c28e8)
- [#1915 head at 6094e85](https://github.com/rinnegannn/optax/blob/6094e857308343de82bfa8e0007ef89c0b968088/optax/losses/_classification.py) (Git blob 6ce8ac6375cb0666c0522f716279bc169c7368ef)
- [#1916 head at 0c8dae3](https://github.com/Ayushdevo/optax/blob/0c8dae33271b662fd57e28ad7a795b1f45042e43/optax/losses/_classification.py) (Git blob 624f027b557131f5f76b1db2735dc52330d287cd)

The upstream files remain subject to their respective license; they are not reproduced here. Verify hashes with `git hash-object`, install the pinned dependencies in an isolated Python environment, save the following as `verify.py`, and run `python verify.py base pr1915 pr1916`.

```python
from pathlib import Path
import importlib.util
import sys, itertools, json
import numpy as np
import jax
import jax.numpy as jnp
import optax
def module(name):
    spec=importlib.util.spec_from_file_location(name,Path(name+'.py'))
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def oracle(a,b,mask):
    a0,b0=np.broadcast_arrays(np.asarray(a,np.float64),np.asarray(b,np.float64))
    mask=np.broadcast_to(mask,a0.shape)
    def logsoft(x):
        x=np.where(mask,x,-np.inf)
        z=x-np.max(x,axis=-1,keepdims=True)
        return z-np.log(np.exp(z).sum(axis=-1,keepdims=True))
    lp,lq=logsoft(a0),logsoft(b0)
    p,q=np.exp(lp),np.exp(lq)
    diff=np.zeros_like(lp)
    np.subtract(lq,lp,out=diff,where=mask)
    k=np.sum(q*diff,axis=-1)
    ga=np.where(mask,p-q,0)
    gb=np.where(mask,q*(diff-k[:,None]),0)
    if a.shape[0]==1: ga=ga.sum(axis=0,keepdims=True)
    if b.shape[0]==1: gb=gb.sum(axis=0,keepdims=True)
    return k,ga,gb
def evaluate(name):
    f=module(name).kl_divergence_with_logits
    rng=np.random.default_rng(81)
    report={}
    for dtype,layout,jit,masked in itertools.product((jnp.bfloat16,jnp.float16),('equal','shared_logits','shared_targets'),(False,True),(False,True)):
        bucket=report.setdefault(layout,{'n':0,'loss_exact':0,'gx_exact':0,'gy_exact':0,'gx_elements':0,'gy_elements':0,'gx_round_matches':0,'gy_round_matches':0,'grad_abs_error':0.0,'loss_abs_error':0.0,'shape_dtype_failures':0})
        def evaluate(x,y,m):
            terms=f(x,y,where=m)
            return jnp.sum(terms),terms
        func=jax.value_and_grad(evaluate,argnums=(0,1),has_aux=True)
        if jit: func=jax.jit(func)
        for seed in range(6):
            a=jnp.asarray(rng.normal(size=(1 if layout=='shared_logits' else 5,64))*2,dtype)
            b=jnp.asarray(rng.normal(size=(1 if layout=='shared_targets' else 5,64))*2,dtype)
            mask=rng.random((5,64))>.24 if masked else np.ones((5,64),bool)
            mask[:,0]=True
            mask=jnp.asarray(mask)
            (_,v),(gx,gy)=func(a,b,mask)
            (_,v32),(gx32,gy32)=func(a.astype(jnp.float32),b.astype(jnp.float32),mask)
            exact=[v32.astype(dtype),gx32.astype(dtype),gy32.astype(dtype)]
            want,wx,wy=oracle(a,b,np.asarray(mask))
            bucket['n']+=1
            bucket['loss_exact']+=int(np.array_equal(v,exact[0]))
            bucket['gx_exact']+=int(np.array_equal(gx,exact[1]))
            bucket['gy_exact']+=int(np.array_equal(gy,exact[2]))
            bucket['gx_elements']+=gx.size;bucket['gy_elements']+=gy.size
            bucket['gx_round_matches']+=int(np.sum(gx==exact[1]))
            bucket['gy_round_matches']+=int(np.sum(gy==exact[2]))
            bucket['grad_abs_error']+=float(np.abs(np.asarray(gx,np.float64)-wx).sum()+np.abs(np.asarray(gy,np.float64)-wy).sum())
            bucket['loss_abs_error']+=float(np.abs(np.asarray(v,np.float64)-want).sum())
            bucket['shape_dtype_failures']+=int(gx.shape!=a.shape or gy.shape!=b.shape or gx.dtype!=dtype or gy.dtype!=dtype or v.dtype!=dtype or v.shape!=want.shape)
    print(name,json.dumps(report),flush=True)
if __name__=='__main__':
    print(jax.__version__,optax.__version__,np.__version__,flush=True)
    for name in sys.argv[1:]:evaluate(name)
```

<details><summary>Raw recorded output</summary>

```text
0.12.2 0.2.9 2.3.5
base {"equal": {"n": 48, "loss_exact": 2, "gx_exact": 0, "gy_exact": 0, "gx_elements": 15360, "gy_elements": 15360, "gx_round_matches": 5697, "gy_round_matches": 4461, "grad_abs_error": 2.9106040705276373, "loss_abs_error": 1.4900519971545352, "shape_dtype_failures": 0}, "shared_logits": {"n": 48, "loss_exact": 3, "gx_exact": 0, "gy_exact": 0, "gx_elements": 3072, "gy_elements": 15360, "gx_round_matches": 1090, "gy_round_matches": 4390, "grad_abs_error": 2.6313012708987404, "loss_abs_error": 1.2979056337532802, "shape_dtype_failures": 0}, "shared_targets": {"n": 48, "loss_exact": 2, "gx_exact": 0, "gy_exact": 0, "gx_elements": 15360, "gy_elements": 3072, "gx_round_matches": 5664, "gy_round_matches": 746, "grad_abs_error": 2.019300744774526, "loss_abs_error": 1.4303331927556733, "shape_dtype_failures": 0}}
pr1915 {"equal": {"n": 48, "loss_exact": 48, "gx_exact": 48, "gy_exact": 48, "gx_elements": 15360, "gy_elements": 15360, "gx_round_matches": 15360, "gy_round_matches": 15360, "grad_abs_error": 0.6728156919779199, "loss_abs_error": 0.6808136629706394, "shape_dtype_failures": 0}, "shared_logits": {"n": 48, "loss_exact": 48, "gx_exact": 48, "gy_exact": 48, "gx_elements": 3072, "gy_elements": 15360, "gx_round_matches": 3072, "gy_round_matches": 15360, "grad_abs_error": 0.6135444038291533, "loss_abs_error": 0.597846490379698, "shape_dtype_failures": 0}, "shared_targets": {"n": 48, "loss_exact": 48, "gx_exact": 48, "gy_exact": 48, "gx_elements": 15360, "gy_elements": 3072, "gx_round_matches": 15360, "gy_round_matches": 3072, "grad_abs_error": 0.596402244509839, "loss_abs_error": 0.6153983887007515, "shape_dtype_failures": 0}}
pr1916 {"equal": {"n": 48, "loss_exact": 48, "gx_exact": 48, "gy_exact": 48, "gx_elements": 15360, "gy_elements": 15360, "gx_round_matches": 15360, "gy_round_matches": 15360, "grad_abs_error": 0.6728156919779199, "loss_abs_error": 0.6808136629706394, "shape_dtype_failures": 0}, "shared_logits": {"n": 48, "loss_exact": 48, "gx_exact": 0, "gy_exact": 48, "gx_elements": 3072, "gy_elements": 15360, "gx_round_matches": 1914, "gy_round_matches": 15360, "grad_abs_error": 0.8175012156253435, "loss_abs_error": 0.597846490379698, "shape_dtype_failures": 0}, "shared_targets": {"n": 48, "loss_exact": 48, "gx_exact": 48, "gy_exact": 0, "gx_elements": 15360, "gy_elements": 3072, "gx_round_matches": 15360, "gy_round_matches": 2020, "grad_abs_error": 0.7804386342030597, "loss_abs_error": 0.6153983887007515, "shape_dtype_failures": 0}}
```

</details>

Limitations: This is synthetic numerical validation of fetched modules against a released environment, not a full upstream source build, training benchmark, accelerator comparison, or new algorithm. The two upstream PRs were open when checked, and #1915 had received maintainer approval; no new upstream submission was made.
