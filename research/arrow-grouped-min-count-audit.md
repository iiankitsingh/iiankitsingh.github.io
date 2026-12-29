# Apache Arrow grouped aggregation minimum-count consistency audit

December 30, 2026 (IST). Independent replication of [Apache Arrow #56404](https://github.com/apache/arrow/issues/56404), originally reported by [NamanSingh69](https://github.com/NamanSingh69), who indicated an existing fix and requested the opportunity to work on it. This is independent portfolio research, not a duplicate upstream PR, merged fix, or original discovery.

## Method

For skip_nulls=True and min_count ≥ 1, a group with fewer valid values than min_count should yield a missing result. For the paired aggregations min_max and first_last, the ungrouped API represents the missing result by a structure with both fields null. A direct Python oracle filters nulls, counts valid values, and independently implements eight aggregate functions. The related ungrouped scalar API serves as a second cross-check.

Six synthetic groups contain zero through five valid values and diverse null placements. Three input layouts (contiguous, interleaved, reversed interleaved), two numeric types (int64 and float64), six minimum counts (1–6) and eight aggregation functions yield 1,728 grouped results per version and the same number of ungrouped scalar controls. Group-by uses use_threads=False to preserve order for first and last. Floating-point means are compared within 1e-12 relative/absolute tolerance; missing values and paired structures are compared explicitly. PyArrow 25.0.1 and 27.0.0, Python 3.12.16, Linux x86-64. Two runs per version produced identical JSON.

## Results per version

| Function | Grouped results matching | Ungrouped scalar matching |
|---|---:|---:|
| min | 126/216 | 216/216 |
| max | 126/216 | 216/216 |
| first | 126/216 | 216/216 |
| last | 126/216 | 216/216 |
| min_max | 126/216 | 216/216 |
| first_last | 126/216 | 216/216 |
| sum | 216/216 | 216/216 |
| mean | 216/216 | 216/216 |
| **Total** | **1,188/1,728** | **1,728/1,728** |

Both versions have identical aggregate counts. With sufficient valid values, all 720 grouped controls per version match. Below the threshold, 468 of 1,008 grouped results match and 540 do not. All 540 mismatches per version are among the six operations identified by the reporter; sum and mean remain correct. Across both versions, there are 3,456 grouped results, 1,080 mismatches, and 3,456 matching ungrouped scalar controls. The paired aggregates count as one structured result each, not two separate observations.

For a group [null, -3, null], min_count=3, all eight reference results are missing (paired fields null). Actual min, max, first and last return -3; paired aggregates return -3 for both fields. Sum and mean return null. The study extends the original report across types, ordering, nullable groups and both paired aggregation operations.

This study does not test threaded ordering, skip_nulls=False, min_count=0, other types, development source or the reporter's proposed patch; no full test-suite or patch validation is claimed. It establishes bounded public-API behavior in the tested releases only.

## Reproduce

Save as `audit.py`; run with each stated PyArrow release in isolated Python 3.12 environments, twice per version. The examples use only synthetic group labels and values.

```python
import json, math, platform
from collections import defaultdict
import pyarrow as pa
import pyarrow.compute as pc

groups={
    "empty":[None,None],
    "one":[None,-3,None],
    "two":[8,None,-2],
    "three":[7,2,4],
    "four":[None,9,1,5,2,None],
    "five":[3,1,7,4,0],
}
funcs=("min","max","first","last","min_max","first_last","sum","mean")
def oracle(v, f, n):
    valid=[x for x in v if x is not None]
    if len(valid)<n:
        if f=="min_max":return {"min":None,"max":None}
        if f=="first_last":return {"first":None,"last":None}
        return None
    return {"min":lambda:min(valid),"max":lambda:max(valid),
            "first":lambda:valid[0],"last":lambda:valid[-1],
            "sum":lambda:sum(valid),"mean":lambda:sum(valid)/len(valid),
            "min_max":lambda:{"min":min(valid),"max":max(valid)},
            "first_last":lambda:{"first":valid[0],"last":valid[-1]}}[f]()
def same(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):
        return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    return a==b
base=[(k,x) for k,vs in groups.items() for x in vs]
interleaved=[(k,vs[i]) for i in range(max(map(len,groups.values())))
             for k,vs in groups.items() if i<len(vs)]
layouts={"contiguous":base,"interleaved":interleaved,"reversed":list(reversed(interleaved))}
rows=[]
for dtype in [pa.int64(),pa.float64()]:
    for order,pairs in layouts.items():
        by_key=defaultdict(list)
        for k,v in pairs: by_key[k].append(v)
        table=pa.table({"k":[k for k,_ in pairs],"v":pa.array([v for _,v in pairs],type=dtype)})
        for n in range(1,7):
            opts=pc.ScalarAggregateOptions(skip_nulls=True,min_count=n)
            result=table.group_by("k",use_threads=False).aggregate([("v",f,opts) for f in funcs]).to_pylist()
            for row in result:
                vals=by_key[row["k"]]
                for f in funcs:
                    exp=oracle(vals,f,n)
                    scalar=getattr(pc,f)(pa.array(vals,type=dtype),options=opts).as_py()
                    got=row["v_"+f]
                    rows.append(dict(dtype=str(dtype),layout=order,n=n,group=row["k"],f=f,
                                     expected=exp,scalar=scalar,grouped=got,
                                     meets=sum(v is not None for v in vals)>=n))
def summary(rs):
    return dict(n=len(rs),grouped_matches=sum(same(r["grouped"],r["expected"]) for r in rs),
                scalar_matches=sum(same(r["scalar"],r["expected"]) for r in rs))
result=dict(pyarrow=pa.__version__,python=platform.python_version(),arch=platform.machine(),
            total=summary(rows),meets=summary([r for r in rows if r["meets"]]),
            below=summary([r for r in rows if not r["meets"]]),
            by_function={f:summary([r for r in rows if r["f"]==f]) for f in funcs},
            example=[r for r in rows if r["dtype"]=="int64" and r["layout"]=="contiguous" and r["group"]=="one" and r["n"]==3])
print(json.dumps(result,indent=2,sort_keys=True))

```
