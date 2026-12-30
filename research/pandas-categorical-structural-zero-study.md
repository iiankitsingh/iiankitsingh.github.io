# Distinguishing structural zeros from missing measurements in pandas categorical aggregation

Independent data-engineering reproducibility study · 2026-12-30

## Findings

A zero total may represent a genuine measured zero, an existing group with missing measurements, or a category combination without records. Tested pandas 2.2.3 against Python reference on 162 synthetic datasets, 9,936 input rows, 1,944 configurations varying one to three categorical grouping keys, missingness, observed and dropna.

All 129,065 group-key membership checks, 77,439 size/count/sum0 checks and 1,944 row-conservation checks passed. Under observed=False, strict min_count reference differed only for structural-empty multi-key groups:

| Keys | Empty groups | Zero despite min_count=1 | Zero despite min_count=2 |
|---|---:|---:|---:|
|1|344|0|0|
|2|2810|2810|2810|
|3|9293|9293|9293|

24,206 structural-empty results returned zero rather than missing across both thresholds; existing groups agreed. Explicit count mask matched all 51,626 strict threshold comparisons.

```python
g = df.groupby(keys, observed=False, dropna=False)["value"]
total = g.sum(min_count=1).where(g.count() >= 1)
```

References: [pandas 2.2.3 groupby](https://pandas.pydata.org/pandas-docs/version/2.2.3/reference/api/pandas.DataFrame.groupby.html) and [SeriesGroupBy.sum](https://pandas.pydata.org/pandas-docs/version/2.2.3/reference/api/pandas.core.groupby.SeriesGroupBy.sum.html).

## Reproduce

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3.

```python
import platform
from itertools import product
from collections import defaultdict, Counter
import numpy as np
import pandas as pd

SEED=20261230
rng=np.random.default_rng(SEED)
domains=[['a','b','c','d'],['p','q','r'],['u','v']]
metrics=Counter()
breakdown=defaultdict(Counter)

def norm(k):
    if not isinstance(k,tuple):
        k=(k,)
    return tuple(None if pd.isna(x) else x for x in k)

def scalar(x):
    return None if pd.isna(x) else float(x)

def mapping(s):
    return {norm(k):scalar(v) for k,v in s.items()}

def check(rows,key_count,observed,dropna):
    keys=[str(i) for i in range(key_count)]
    data={k:pd.Categorical([r[i] for r in rows],categories=domains[i])
          for i,k in enumerate(keys)}
    data['value']=[np.nan if r[-1] is None else float(r[-1]) for r in rows]
    df=pd.DataFrame(data)
    actual=df.groupby(keys,observed=observed,dropna=dropna)['value']
    members=defaultdict(list)
    for r in rows:
        k=tuple(r[:key_count])
        if not(dropna and None in k):
            members[k].append(r[-1])
    if observed:
        universe=set(members)
    else:
        levels=[dom+([None] if not dropna and any(r[i] is None for r in rows) else [])
                for i,dom in enumerate(domains[:key_count])]
        universe=set(product(*levels))
    size=mapping(actual.size())
    count=mapping(actual.count())
    zero=mapping(actual.sum(min_count=0))
    one_series=actual.sum(min_count=1)
    two_series=actual.sum(min_count=2)
    one=mapping(one_series)
    two=mapping(two_series)
    strict_one=mapping(one_series.where(actual.count()>=1))
    strict_two=mapping(two_series.where(actual.count()>=2))
    assert all(set(d)==universe for d in (size,count,zero,one,two))
    assert sum(size.values())==sum(map(len,members.values()))
    metrics['configurations']+=1
    metrics['group_key_checks']+=5*len(universe)
    metrics['conservation_checks']+=1
    b=breakdown[(key_count,observed,dropna)]
    for k in universe:
        group=members.get(k,[])
        valid=[v for v in group if v is not None]
        assert size[k]==len(group)
        assert count[k]==len(valid)
        assert zero[k]==sum(valid)
        metrics['size_count_sum0_checks']+=3
        b['groups']+=1
        b['structural']+=not group
        b['observed_all_missing']+=bool(group) and not valid
        for minimum,raw,strict in ((1,one,strict_one),(2,two,strict_two)):
            expected=float(sum(valid)) if len(valid)>=minimum else None
            observed_value=raw[k]
            if observed_value!=expected:
                assert key_count>1 and not observed and not group and observed_value==0
                b[f'structural_zero_min{minimum}']+=1
            assert strict[k]==expected
            metrics['strict_threshold_checks']+=1
            metrics['strict_raw_mismatches']+=observed_value!=expected
        if len(valid)>0 and sum(valid)==0:
            b['observed_measured_zeros']+=1

fixture=[('a','p','u',None),('a','q','u',0),(None,'p','v',2),
         ('a',None,'u',None),('b','q','v',3),('b','q','v',-3)]
for n in (7,31,128):
    for key_missing in (0,.3,.7):
        for value_missing in (0,.5,1):
            for rep in range(6):
                rows=[]
                for i in range(n):
                    k=tuple(None if rng.random()<key_missing else dom[rng.integers(len(dom)-1)]
                            for dom in domains)
                    v=None if rng.random()<value_missing else int(rng.integers(-4,5))
                    rows.append((*k,v))
                rows+=fixture
                metrics['fixtures']+=1
                metrics['input_rows']+=len(rows)
                for key_count,observed,dropna in product((1,2,3),(False,True),(False,True)):
                    check(rows,key_count,observed,dropna)
print(platform.python_version(), np.__version__,pd.__version__)
print(dict(sorted(metrics.items())))
for k,v in sorted(breakdown.items()):
    print(k,dict(sorted(v.items())))
```

Verified output summary:

```text
3.12.16 2.3.5 2.2.3
{'configurations': 1944, 'conservation_checks': 1944,
 'fixtures': 162, 'group_key_checks': 129065, 'input_rows': 9936,
 'size_count_sum0_checks': 77439, 'strict_raw_mismatches': 24206,
 'strict_threshold_checks': 51626}
```

## Limitations

Categorical keys, bounded synthetic integer measurements represented as float64, one pandas version. Repeated configurations not independent samples. Structural zero may be intentional (e.g., inventory reporting); explicit mask implements alternative strict missing-measurement policy. No claim regarding later versions, a novel defect, upstream submission or peer-reviewed publication.
