# Labeled vector cross-product orientation audit

December 30, 2026 (IST). Independent replication of [xarray issue #12170](https://github.com/pydata/xarray/issues/12170), reported by [Kjubikstronk](https://github.com/Kjubikstronk). The report describes a sign reversal when vector components are missing and labels are not sorted. No upstream submission or original discovery is claimed.

## Method

When the complete operand defines a shared ordered basis, supplying the missing component as zero explicitly in that same order should produce the same cross product as the shorter operand with a missing label, consistent with the reporter's expectation. Compute the reference using direct integer determinant formulas. This avoids relying on the xarray cross-product implementation. Label order is not assumed to describe a physical coordinate orientation; it is the basis order defined by the complete operand. Permutation parity is relative to lexicographic sorting.

Test all six permutations of three labels, three missing component positions, both operand sides, three nondegenerate integer vector pairs, and three array layouts (single vector, batch-first, component-first). These 324 cases compare the implicit missing-component call, an explicitly zero-filled full-vector control and a diagnostic using public reindex with fill_value=0 in the complete operand's order. Results are reselected in that order and compared exactly with the determinant reference. Installed xarray 2026.12.0, pandas 3.1.2, NumPy 2.5.5, Python 3.12.16, Linux x86-64. Two runs produced byte-identical aggregate reports.

## Results

| Basis order relative to sorted labels | Cases | Implicit matches | Sign reversed | Explicit matches | Reindex diagnostic matches |
|---|---:|---:|---:|---:|---:|
| Even permutation | 162 | 162 | 0 | 162 | 162 |
| Odd permutation | 162 | 0 | 162 | 162 | 162 |
| **Total** | **324** | **162** | **162** | **324** | **324** |

The missing component occurs in each operand side in 162 cases; for each side 81 results are sign reversed. Each of the three layouts likewise yields 54 correct and 54 sign-reversed cases. In the reporter's lon, lat, z order the implicit missing-z result is [-12, 6, 3] while the determinant and both full-vector controls give [12, -6, -3]. Every failed case is exactly the negative of the expected array.

The results extend the existing report to all label permutations, both operand sides and batch layouts. They establish equivalence with explicit zero-fill under the tested complete-basis convention, rather than a new general rule for cross products. Limitations: single missing component, one fully labeled three-component operand, exact integer synthetic input and the released version listed above. Both operands missing components, incompatible coordinate sets, alternate array backends and a source patch were not tested. No upstream fix or original discovery is claimed.

## Reproduce

Save as `audit.py`; run twice in an isolated Python 3.12 environment with the versions listed above. All arrays are synthetic.

```python
import json, platform, itertools
import numpy as np
import pandas as pd
import xarray as xr
def cross_formula(x,y):
    a,b,c=np.moveaxis(x,-1,0)
    d,e,f=np.moveaxis(y,-1,0)
    return np.stack([b*f-c*e,c*d-a*f,a*e-b*d],axis=-1)
vectors=[([1,2,3],[4,5,6]),([-3,5,2],[2,-4,7]),([4,-1,2],[-5,3,1])]
rows=[]
for labels in itertools.permutations(["lon","lat","z"]):
    labels=list(labels)
    parity=sum(labels[i]>labels[j] for i in range(3) for j in range(i+1,3))%2
    for missing in range(3):
        for side in ["left","right"]:
            for vx,vy in vectors:
                for layout in ["scalar","batch_first","component_first"]:
                    a=np.array(vx,dtype=np.int64);b=np.array(vy,dtype=np.int64)
                    if layout!="scalar":
                        a=np.stack([a,2*a+1])
                        b=np.stack([b,-b+2])
                    if side=="left":a[...,missing]=0
                    else:b[...,missing]=0
                    ref=cross_formula(a,b)
                    def make(x):
                        if layout=="scalar":
                            return xr.DataArray(x,dims="c",coords={"c":labels})
                        if layout=="batch_first":
                            return xr.DataArray(x,dims=("sample","c"),coords={"c":labels})
                        return xr.DataArray(x.T,dims=("c","sample"),coords={"c":labels})
                    A,B=make(a),make(b)
                    short_labels=[l for i,l in enumerate(labels) if i!=missing]
                    X,Y=(A.sel(c=short_labels),B) if side=="left" else (A,B.sel(c=short_labels))
                    def get(x,y):
                        return xr.cross(x,y,dim="c").sel(c=labels).transpose(...,"c").values
                    obs=get(X,Y)
                    explicit=get(A,B)
                    diagnostic=get(X.reindex(c=labels,fill_value=0),Y.reindex(c=labels,fill_value=0))
                    rows.append(dict(labels=labels,parity=parity,missing=missing,side=side,layout=layout,
                                     correct=bool(np.array_equal(obs,ref)),
                                     explicit=bool(np.array_equal(explicit,ref)),
                                     diagnostic=bool(np.array_equal(diagnostic,ref)),
                                     flipped=bool(np.array_equal(obs,-ref) and not np.array_equal(obs,ref)),
                                     expected=ref.tolist(),observed=obs.tolist()))
def summary(rs):
    return dict(n=len(rs),correct=sum(r["correct"] for r in rs),
                explicit=sum(r["explicit"] for r in rs),diagnostic=sum(r["diagnostic"] for r in rs),
                sign_reversed=sum(r["flipped"] for r in rs))
out=dict(python=platform.python_version(),arch=platform.machine(),
    xarray=xr.__version__,numpy=np.__version__,pandas=pd.__version__,
    total=summary(rows),by_parity={str(p):summary([r for r in rows if r["parity"]==p]) for p in [0,1]},
    by_side={s:summary([r for r in rows if r["side"]==s]) for s in ["left","right"]},
    by_layout={l:summary([r for r in rows if r["layout"]==l]) for l in ["scalar","batch_first","component_first"]},
    example=next(r for r in rows if r["labels"]==["lon","lat","z"] and r["missing"]==2 and r["side"]=="left" and r["layout"]=="scalar"))
print(json.dumps(out,indent=2,sort_keys=True))

```
