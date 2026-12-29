# CPU checkpointed-gradient replication on Linux x86-64

29 December 2026. Independent numerical validation of [JAX issue #43724](https://github.com/jax-ml/jax/issues/43724), originally reported by monken on Apple Silicon. This is a local research replication, not the original discovery, not an upstream patch or merge, and not a claim that the underlying compiler defect has been diagnosed or fixed.

## Findings

On Linux x86-64, Python 3.12.16, JAX/jaxlib 0.12.2, NumPy 2.6.0, a single CPU device, we reproduce the reported failure using the report-shaped fixture at 4,096 and 4,097 rows. The comparison is against a separately derived float64 NumPy analytic gradient of RMS normalization followed by multiplication by a matrix, with an un-mapped JAX VJP as a second control.

Across 33 matched fixtures per mode (three reporter-shaped fixtures plus 30 separately seeded NumPy-generated fixtures with widths 8, 16, 32 and row counts 2,048, 4,095, 4,096, 4,097, 8,192) we evaluated 132 mapped gradients across two compiler settings, comprising 10,878,976 scalar gradient elements. These are deterministic fixed-fixture observations, not independent statistical samples.

| Mode | Default CPU: above 1e-5 relative L2 error | Default max relative error | YNN fusion-disabled control: above 1e-5 | Fusion-disabled max relative error |
| --- | ---: | ---: | ---: | ---: |
| Plain map | 0/33 | 9.18e-8 | 0/33 | 9.48e-8 |
| Checkpointed map | 20/33 | 0.3418003 | 0/33 | 8.77e-8 |

All 20 tested checkpointed fixtures at or above 4,096 rows had large relative L2 error (16.87–34.18%); every tested smaller case matched within 1e-5. No nonfinite output was observed. The ordinary un-mapped VJP agreed with the analytic derivative to below 9.11e-8 for all tested settings. The experimental compiler-setting control from the original report removed the observed discrepancy in all 33 checkpointed cases. This does not establish the exact compiler root cause or a universal production workaround; the setting can change performance and has not been evaluated here for other workloads.

Three report-shaped fixtures (both plain and checkpointed, six outputs) repeated exactly in a fresh default CPU process. The independent analytic derivative was additionally checked by central finite difference on 20 coordinates of a small float64 fixture, maximum absolute error 6.75e-10.

## Full observed relative errors

The four error columns below report relative L2 error against the float64 analytic reference. Values shown rounded for readability.

| Input generator | Rows | Width | Seed | Default plain | Default checkpoint | Control plain | Control checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reported-seed | 4095 | 16 | 0 | 8.5938506e-08 | 7.824351e-08 | 9.0338462e-08 | 8.3459389e-08 |
| reported-seed | 4096 | 16 | 0 | 8.891438e-08 | 0.24257658 | 9.0590396e-08 | 8.3087946e-08 |
| reported-seed | 4097 | 16 | 0 | 8.760517e-08 | 0.2434218 | 9.0507117e-08 | 8.3155373e-08 |
| numpy-fixtures | 2048 | 8 | 17 | 8.7701174e-08 | 8.0833151e-08 | 8.8328527e-08 | 8.201493e-08 |
| numpy-fixtures | 2048 | 8 | 59 | 8.7913157e-08 | 8.0385988e-08 | 8.9199594e-08 | 8.1807143e-08 |
| numpy-fixtures | 2048 | 16 | 17 | 8.5306402e-08 | 7.7667262e-08 | 8.9092608e-08 | 8.2251093e-08 |
| numpy-fixtures | 2048 | 16 | 59 | 8.4935047e-08 | 7.6741434e-08 | 9.0513119e-08 | 8.2160471e-08 |
| numpy-fixtures | 2048 | 32 | 17 | 8.3809102e-08 | 7.637183e-08 | 9.38602e-08 | 8.6974316e-08 |
| numpy-fixtures | 2048 | 32 | 59 | 8.4313249e-08 | 7.6059387e-08 | 9.3581011e-08 | 8.6961908e-08 |
| numpy-fixtures | 4095 | 8 | 17 | 8.6455225e-08 | 7.9706036e-08 | 8.8385448e-08 | 8.0710596e-08 |
| numpy-fixtures | 4095 | 8 | 59 | 8.7692977e-08 | 8.004902e-08 | 8.7105556e-08 | 7.9911607e-08 |
| numpy-fixtures | 4095 | 16 | 17 | 8.5074697e-08 | 7.6557224e-08 | 9.0428368e-08 | 8.3310203e-08 |
| numpy-fixtures | 4095 | 16 | 59 | 8.5148942e-08 | 7.7694297e-08 | 8.9366889e-08 | 8.2086725e-08 |
| numpy-fixtures | 4095 | 32 | 17 | 8.3132727e-08 | 7.519813e-08 | 9.320115e-08 | 8.636278e-08 |
| numpy-fixtures | 4095 | 32 | 59 | 8.3049804e-08 | 7.5605709e-08 | 9.3429057e-08 | 8.6100363e-08 |
| numpy-fixtures | 4096 | 8 | 17 | 9.1756136e-08 | 0.32289887 | 8.8454371e-08 | 8.0233275e-08 |
| numpy-fixtures | 4096 | 8 | 59 | 9.1202799e-08 | 0.34180032 | 8.8669087e-08 | 8.1047495e-08 |
| numpy-fixtures | 4096 | 16 | 17 | 8.7065755e-08 | 0.23341098 | 9.0829607e-08 | 8.3198005e-08 |
| numpy-fixtures | 4096 | 16 | 59 | 8.8315619e-08 | 0.24463808 | 9.0006093e-08 | 8.2388627e-08 |
| numpy-fixtures | 4096 | 32 | 17 | 8.5933283e-08 | 0.17672249 | 9.2856002e-08 | 8.5481729e-08 |
| numpy-fixtures | 4096 | 32 | 59 | 8.6054112e-08 | 0.17735968 | 9.4581413e-08 | 8.6969455e-08 |
| numpy-fixtures | 4097 | 8 | 17 | 8.9615379e-08 | 0.33789289 | 8.8727788e-08 | 8.1665867e-08 |
| numpy-fixtures | 4097 | 8 | 59 | 8.8559977e-08 | 0.33006723 | 8.660308e-08 | 8.0485504e-08 |
| numpy-fixtures | 4097 | 16 | 17 | 8.8171601e-08 | 0.24460924 | 9.0724256e-08 | 8.2818334e-08 |
| numpy-fixtures | 4097 | 16 | 59 | 8.7429175e-08 | 0.2395776 | 9.0063721e-08 | 8.2543953e-08 |
| numpy-fixtures | 4097 | 32 | 17 | 8.6818236e-08 | 0.17054772 | 9.3669434e-08 | 8.6486874e-08 |
| numpy-fixtures | 4097 | 32 | 59 | 8.62924e-08 | 0.16872309 | 9.3733386e-08 | 8.6763955e-08 |
| numpy-fixtures | 8192 | 8 | 17 | 8.9961386e-08 | 0.32776757 | 8.7339678e-08 | 8.0151361e-08 |
| numpy-fixtures | 8192 | 8 | 59 | 9.1644794e-08 | 0.33286504 | 8.9260897e-08 | 8.1185914e-08 |
| numpy-fixtures | 8192 | 16 | 17 | 8.7441426e-08 | 0.24053558 | 8.9401163e-08 | 8.1800002e-08 |
| numpy-fixtures | 8192 | 16 | 59 | 8.8649823e-08 | 0.23785584 | 9.0104195e-08 | 8.2371665e-08 |
| numpy-fixtures | 8192 | 32 | 17 | 8.7231792e-08 | 0.17693173 | 9.4755821e-08 | 8.7624303e-08 |
| numpy-fixtures | 8192 | 32 | 59 | 8.6176544e-08 | 0.17324888 | 9.35477e-08 | 8.6217251e-08 |

## Reproduction

Use a fresh Python 3.12 environment and the exact tested dependencies. The second run is a diagnostic use of the report's experimental optimization setting, not a recommended production configuration.

```sh
python -m pip install 'jax[cpu]==0.12.2' 'numpy==2.6.0' 'ml_dtypes==0.7.0'
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=default.json python audit.py
OUT=fusion-disabled.json XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type= python audit.py
```

Save the following unmodified runner as audit.py.

```python
"""Independent CPU gradient check inspired by JAX issue #43724."""
import csv, itertools, json, os, platform
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import jaxlib

EPS=1e-5

def model(x,w):
    r=jax.lax.rsqrt(jnp.square(x).mean(-1,keepdims=True)+EPS)
    return (x*r)@w

def reference(x,w,ct,s):
    x,w,ct,s=(np.asarray(t,dtype=np.float64) for t in (x,w,ct,s))
    upstream=np.sum(ct*s[:,None,None],axis=0)@w.T
    r=1/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+EPS)
    return upstream*r - x*np.mean(upstream*x,axis=-1,keepdims=True)*r**3

def run_case(rows,width,seed,source):
    s=jnp.arange(1.,4.)
    if source=="reported-seed":
        k1,k2,k3=jax.random.split(jax.random.key(seed),3)
        x=jax.random.normal(k1,(rows,width))
        w=jax.random.normal(k2,(width,4))
        ct=jax.random.normal(k3,(3,rows,4))
    else:
        rng=np.random.default_rng(seed)
        x,w,ct=map(jnp.asarray, (rng.normal(size=(rows,width)).astype(np.float32),rng.normal(size=(width,4)).astype(np.float32),rng.normal(size=(3,rows,4)).astype(np.float32)))
    expected=reference(x,w,ct,s)
    # Independent un-mapped JAX VJP control, in addition to float64 analytic oracle.
    direct=jax.vjp(lambda u:model(u,w),x)[1]((ct*s[:,None,None]).sum(0))[0]
    direct_error=float(np.linalg.norm(np.asarray(direct,dtype=np.float64)-expected)/np.linalg.norm(expected))
    records=[]
    for mode,wrap in [("plain",lambda f:f),("checkpoint",jax.checkpoint)]:
        step=wrap(lambda u,a:model(u,w)*a)
        mapped=lambda u:jax.lax.map(lambda a:step(u,a),s)
        actual=jax.jit(lambda u:jax.vjp(mapped,u)[1](ct)[0])(x)
        arr=np.asarray(actual,dtype=np.float64)
        err=float(np.linalg.norm(arr-expected)/np.linalg.norm(expected))
        diff_direct=float(np.linalg.norm(arr-np.asarray(direct,dtype=np.float64))/np.linalg.norm(expected))
        record=dict(rows=rows,width=width,seed=seed,source=source,mode=mode,relative_error=err,
                    direct_relative_error=direct_error,error_vs_direct=diff_direct,finite=bool(np.isfinite(arr).all()),elements=arr.size)
        records.append(record)
    return records

def main():
    output=Path(os.environ.get("OUT","results.json"))
    records=[]
    # Reporter-shaped cases then a disjoint synthetic fixture grid spanning threshold.
    for n in [4095,4096,4097]:
        records.extend(run_case(n,16,0,"reported-seed"))
    for n,d,seed in itertools.product([2048,4095,4096,4097,8192],[8,16,32],[17,59]):
        records.extend(run_case(n,d,seed,"numpy-fixtures"))
    meta=dict(jax=jax.__version__,jaxlib=jaxlib.__version__,numpy=np.__version__,python=platform.python_version(),
              platform=platform.platform(),machine=platform.machine(),devices=[str(x) for x in jax.devices()],
              flags=os.environ.get("XLA_FLAGS",""))
    payload=dict(environment=meta,records=records)
    output.write_text(json.dumps(payload,indent=2)+"\n")
    print(meta)
    for mode in ("plain","checkpoint"):
        a=[x for x in records if x["mode"]==mode]
        print(mode,"cases",len(a),"elements",sum(x["elements"] for x in a),"max rel",max(x["relative_error"] for x in a),
              "max vs direct",max(x["error_vs_direct"] for x in a),"above 1e-5",sum(x["relative_error"]>1e-5 for x in a))
    assert all(x["finite"] for x in records)

if __name__=="__main__":main()
```

Original archived runner SHA-256: 1aec5329d9f8f6fe2f1ba9d1eefbccb271e4ca9d809324047e227a7d22d37d0d. The JSON result hashes from this Linux build were 8023406bc960d3fb9391257272e3f7498e4b4908d5ef3d6fbe022b32df161557 (default), 73c570547eaa3d7fb93f4b76de00b944cf2781ad18833d77704963fd398f0a9f (control). Exact binary agreement across different platforms and versions is not assumed.

The analytic reference for one row uses r=1/sqrt(mean(x²)+eps) and g=(sum of scale-weighted cotangents) @ W.T. The derivative is r*g − x*mean(x*g)*r³. The comparison checks the represented float32 inputs, rather than a different random draw. No upstream source build, complete JAX test suite, TPU/GPU test, or production training benchmark was run. All data are synthetic. Automated development assistance was used. Source report credit belongs to its original author. No upstream issue comment or PR has been submitted; JAX requires personal responsibility and human-authored technical communication under its [contribution guidance](https://docs.jax.dev/en/latest/contributing.html).
