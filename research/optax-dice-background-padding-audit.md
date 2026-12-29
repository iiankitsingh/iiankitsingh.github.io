# Multiclass generalized Dice: background-padding invariance audit

December 30, 2026 (IST). Independent replication of [Google DeepMind Optax issue #1960](https://github.com/google-deepmind/optax/issues/1960), originally reported by [mangeshraut712](https://github.com/mangeshraut712). The relevant [source revision](https://github.com/google-deepmind/optax/blob/ca1031f592deb4cd8ba51fe73c880c1965e1cb7e/optax/losses/_segmentation.py#L246-L264) normalizes inverse-squared class frequencies before excluding the background class. The reporter already suggested normalizing only the retained classes. This is independent research, not an upstream submission or original discovery.

## Method

For each included class c, compute the soft Dice loss independently as 1 − (intersection + smooth) / ((predicted mass + target mass)/2 + smooth). The intended retained-class weighted mean is the sum of those losses weighted by inverse-squared target frequencies plus the existing epsilon of 1e-7, normalized over retained classes. Frequencies are calculated across batch and spatial dimensions; each image's losses are weighted and batch-averaged. With the background excluded, appending perfectly predicted background-only pixels cannot change any retained class's counts or Dice losses. All foreground classes are present in these fixtures, so absent-class behavior is outside scope.

Synthetic fixtures cross 2, 3 and 5 classes, batch sizes 1 and 2, five background counts (1, 2, 5, 20, 100), three prediction modes (perfect, mixed, missed), two smoothing values (0, 1), and both ignore-background settings. Actual Optax 0.2.9 public API, JAX 0.12.2 CPU, NumPy 2.5.5, Python 3.12.16, Linux x86-64. Compare float32 results against float64 NumPy reference at absolute tolerance 2e-6. A diagnostic uses the reporter's retained-class normalization through the public Dice API, without changing installed Optax code. Two runs yielded identical aggregate JSON.

## Results

| Setting | Cases | Existing API matches | Diagnostic matches |
|---|---:|---:|---:|
| Exclude background, 2 classes | 60 | 28 | 60 |
| Exclude background, 3 classes | 60 | 20 | 60 |
| Exclude background, 5 classes | 60 | 20 | 60 |
| **Exclude background overall** | **180** | **68** | **180** |
| Retain background | 180 | 180 | 180 |
| **Total** | **360** | **248** | **360** |

The diagnostic corrects 112 failing cases while preserving all 180 retain-background controls and 120 perfect-prediction results (the latter overlap both settings). Maximum background-excluded absolute discrepancy falls from 0.99979997 to 5.96e-8.

In a two-class complete miss (one missed foreground pixel, zero smooth), the reference is always 1. The existing API returns 1.0, 1.59999990, 1.92307699, 1.99501240 and 1.99979997 for the five background counts. The diagnostic returns 1.0 in every case.

This extends the existing report across multiclass, batch-size, smoothing and partial-error conditions. Limitations: forward eager probabilities only, positive class frequencies, fixed synthetic geometry, a particular released version. No gradient/JIT, absent-class, full test suite or current-main behavior is claimed. The diagnostic is not a merged patch and does not establish clinical suitability.

## Reproduce

Run in an isolated environment with the dependency versions above, using `JAX_PLATFORMS=cpu python audit.py`. The script uses the public APIs and no external data.

```python
import json, platform
import numpy as np
import jax
import jax.numpy as jnp
import optax

def oracle(p,t,smooth,ignore):
    # Independent arithmetic in float64, using explicit per-class Dice.
    f=t.sum(axis=(0,1))
    keep=np.arange(1 if ignore else 0, t.shape[-1])
    weights=1/(f[keep]**2+1e-7)
    weights=weights/weights.sum()
    p,t=p[...,keep],t[...,keep]
    loss=1-(np.sum(p*t,axis=1)+smooth)/((p.sum(axis=1)+t.sum(axis=1))/2+smooth)
    return float(np.mean(loss @ weights))

def diagnostic(p,t,smooth,ignore):
    # Apply the reporter's retained-class normalization idea using the public
    # dice_loss API. This is a diagnostic, not a patched Optax build.
    c=t.shape[-1]
    f=jnp.sum(t,axis=(0,1))
    w=1/(f**2+1e-7)
    if ignore:
        fg=w[1:]/jnp.sum(w[1:])*(c-1)
        w=jnp.concatenate([jnp.zeros(1,dtype=w.dtype),fg])
    else:
        w=w/jnp.sum(w)*c
    return float(jnp.mean(optax.losses.dice_loss(p,t,smooth=smooth,
        class_weights=w,apply_softmax=False,reduction="none",ignore_background=ignore)))

rows=[]
for c in [2,3,5]:
    for batch in [1,2]:
        for padding in [1,2,5,20,100]:
            labels=np.array([1]*1+sum(([k]*k for k in range(2,c)),[])+[0]*padding)
            t=np.eye(c,dtype=np.float64)[np.tile(labels,(batch,1))]
            # All foreground classes are present in every image.
            for mode in ["perfect","mixed","missed"]:
                p=t.copy()
                fg=labels!=0
                if mode=="missed":
                    p[:,fg,:]=np.eye(c)[0]
                elif mode=="mixed":
                    p[:,fg,:]=.625*p[:,fg,:]+.375*np.eye(c)[0]
                for smooth in [0.,1.]:
                    for ignore in [False,True]:
                        pj,tj=jnp.asarray(p,dtype=jnp.float32),jnp.asarray(t,dtype=jnp.float32)
                        expected=oracle(p,t,smooth,ignore)
                        actual=float(optax.losses.multiclass_generalized_dice_loss(
                            pj,tj,smooth=smooth,ignore_background=ignore,apply_softmax=False))
                        proposed=diagnostic(pj,tj,smooth,ignore)
                        rows.append(dict(c=c,batch=batch,padding=padding,mode=mode,smooth=smooth,
                            ignore=ignore,expected=expected,actual=actual,diagnostic=proposed))

def summary(rows):
    return dict(n=len(rows),
        actual_pass=sum(abs(r["actual"]-r["expected"]) <= 2e-6 for r in rows),
        diagnostic_pass=sum(abs(r["diagnostic"]-r["expected"]) <= 2e-6 for r in rows),
        actual_max_error=max(abs(r["actual"]-r["expected"]) for r in rows),
        diagnostic_max_error=max(abs(r["diagnostic"]-r["expected"]) for r in rows))
out=dict(optax=optax.__version__,jax=jax.__version__,numpy=np.__version__,python=platform.python_version(),
    arch=platform.machine(),
    ignore=summary([r for r in rows if r["ignore"]]),
    retain=summary([r for r in rows if not r["ignore"]]),
    perfect=summary([r for r in rows if r["mode"]=="perfect"]),
    by_class={str(c):summary([r for r in rows if r["ignore"] and r["c"]==c]) for c in [2,3,5]},
    example=[r for r in rows if r["ignore"] and r["c"]==2 and r["batch"]==1 and r["smooth"]==0 and r["mode"]=="missed"])
print(json.dumps(out,indent=2,sort_keys=True))

```
