# Missing boundary keys in pandas multi-column top-k selection

**29 December 2026 · Independent validation · Not peer reviewed**

This research note was prepared with automated coding assistance for this portfolio. It is a proposed candidate correction, not an upstream PR, accepted fix, or claim of original discovery. Credit for the original report goes to Lee7417 in [pandas issue #73366](https://github.com/pandas-dev/pandas/issues/73366), which was still awaiting triage at this check.

## Finding

In the pinned source, multi-column `nlargest` and `nsmallest` progressively restrict tied rows by comparing each candidate value against the current boundary. If that boundary is missing, ordinary equality returns false for NaN or propagates an unknown mask for nullable values. A missing boundary should instead identify the missing values as the unresolved group so later sort keys determine the selected rows. The proposed candidate distinguishes missing and nonmissing boundaries. No project-level change has been made.

## Experiment

Fetched source: [pandas commit 784e1bab](https://github.com/pandas-dev/pandas/blob/784e1bab7bf51a49de967e02395e9bd6352886be/pandas/core/methods/selectn.py), Git blob `5ac99bdf9eac717afdca1be553ad67a15ee92a0f`. The pinned SelectNFrame and SelectNSeries classes were bound temporarily to the installed public DataFrame API in a local Python 3.12 process using pandas 3.1.2 and NumPy 2.5.5. Inputs are synthetic. The independent oracle uses full stable lexicographic sorting and a boundary-tie extension for `keep="all"`.

| Fixture family | Baseline exact row selections | Candidate exact row selections |
| --- | ---: | ---: |
| Missing first key | 784/1,152 | 1,152/1,152 |
| Missing middle key | 974/1,152 | 1,152/1,152 |
| Entire first column missing | 405/1,152 | 1,152/1,152 |
| No-missing controls | 1,152/1,152 | 1,152/1,152 |
| **Initial matrix (first/all)** | **3,315/4,608** | **4,608/4,608** |
| **Independent keep-last extension, distinct full keys** | **713/1,120** | **1,120/1,120** |
| **Combined** | **4,028/5,728** | **5,728/5,728** |

The extension deliberately includes a unique final sort key, so no ambiguity about which tied row to retain is present. It spans nullable and ordinary numeric dtypes, datetimes, two and three sort keys, duplicate row labels, five requested result sizes and both sorts. The candidate corrected 1,700 baseline mismatches across the two matrices, including baseline exceptions. Separately, 18 focused reproductions across all three keep modes and three numeric dtypes passed on the candidate (baseline 0/18). No-missing controls were unchanged. This does not establish correctness of every possible tie policy for `keep="last"`.

## Reproduction

In an isolated environment with the versions above, save the source linked above as `base.py`, check its hash with `git hash-object base.py`, and copy it to `candidate.py`. Apply the following experimental patch to the copy with `patch candidate.py < missing-border.patch`. The source and patch context are from pandas (BSD-3-Clause); preserve the upstream license.

<details><summary>Experimental patch</summary>

```diff
--- a/pandas/core/methods/selectn.py
+++ b/pandas/core/methods/selectn.py
@@ -29,6 +29,8 @@
     CategoricalDtype,
 )
 
+from pandas.core.dtypes.missing import isna
+
 from pandas.core import algorithms
 from pandas.core.indexes.api import default_index
 
@@ -282,7 +284,11 @@
             # Now find all values which are equal to
             # the (nsmallest: largest)/(nlargest: smallest)
             # from our series.
-            border_value = values == values[values.index[-1]]
+            last_value = values.iloc[-1]
+            if isna(last_value):
+                border_value = values.isna()
+            else:
+                border_value = (values == last_value).fillna(False)
 
             # Some of these values are among the top-n
             # some aren't.
```

</details>

Save the following tested harnesses as the named files. Execute `python verify.py`, `python regression.py`, and `python keep_last_distinct.py`.

<details><summary>verify.py — initial matrix and independent oracle</summary>

```python
import ast
import importlib.util
import itertools
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pandas.core.methods.selectn as installed

def module(name):
    spec=importlib.util.spec_from_file_location(name,Path(name+'.py'))
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def expected(df, cols, n, method, keep):
    sort=df.sort_values(cols,ascending=method=='nsmallest',kind='stable')
    if n<=0: return sort.iloc[:0]
    if keep!='all' or n>=len(sort): return sort.iloc[:n]
    border=sort.iloc[n-1]
    key=sort[cols]
    eq=pd.DataFrame({col: key[col].isna() if pd.isna(border[col]) else key[col].eq(border[col]).fillna(False) for col in cols}).all(axis=1)
    return sort.iloc[:n+int(eq.iloc[n:].sum())]

def run():
    base, cand=module('base'),module('candidate')
    orig=installed.SelectNFrame
    counts={}
    rng=np.random.default_rng(12)
    for dtype in ('float64','Float64','Int64','datetime64[ns]'):
      for pattern in ('leading', 'middle', 'allmissing', 'none'):
       for width in (2,3):
        for seed in range(6):
         vals=rng.integers(0,4,(8,width)).astype(float)
         if pattern=='leading': vals[:5,0]=np.nan
         elif pattern=='middle': vals[1:5,1]=np.nan; vals[3:5,0]=np.nan
         elif pattern=='allmissing': vals[:,0]=np.nan
         df=pd.DataFrame({f'k{i}':pd.Series(vals[:,i],dtype=dtype) if dtype!='datetime64[ns]' else pd.to_datetime(vals[:,i],unit='D') for i in range(width)})
         df['id']=np.arange(len(df))
         df.index=[0,0,1,1,2,2,3,3]
         cols=list(df.columns[:-1])
         for method, n, keep in itertools.product(('nlargest','nsmallest'),(0,1,2,4,7,8),('first','all')):
          want=expected(df,cols,n,method,keep)
          bucket=counts.setdefault(pattern,{'total':0,'base_match':0,'candidate_match':0,'base_errors':0,'candidate_errors':0,'base_key_match':0,'candidate_key_match':0})
          bucket['total']+=1
          for label,m in (('base',base),('candidate',cand)):
           installed.SelectNFrame=m.SelectNFrame
           try:
              got=getattr(df,method)(n,cols,keep=keep)
              ok=got['id'].tolist()==want['id'].tolist()
              bucket[label+'_match']+=ok
              key=lambda z: [tuple(None if pd.isna(v) else v for v in row) for row in z[cols].itertuples(index=False,name=None)]
              bucket[label+'_key_match']+=key(got)==key(want)
              if not ok and label=='candidate' and bucket['total']<15: print('candidate mismatch',dtype,pattern,width,seed,method,n,keep,got.id.tolist(),want.id.tolist())
           except Exception as e:
              bucket[label+'_errors']+=1
              if bucket[label+'_errors']<=2: print(label,type(e).__name__,str(e))
    installed.SelectNFrame=orig
    print(counts)
if __name__=='__main__':run()
```

</details>

<details><summary>regression.py — focused examples</summary>

```python
from verify import module, installed
import pandas as pd

orig=installed.SelectNFrame
for label in ('base','candidate'):
    installed.SelectNFrame=module(label).SelectNFrame
    counts=[0,0]
    for dtype in ('float64','Float64','Int64'):
      df=pd.DataFrame({'a':pd.Series([1,None,None],dtype=dtype),'b':[0,1,2]})
      for method,expected in (('nlargest',[0,2]),('nsmallest',[0,1])):
       for keep in ('first','last','all'):
        counts[0]+=1
        counts[1]+=getattr(df,method)(2,['a','b'],keep=keep).index.tolist()==expected
    print(label,counts[1], '/',counts[0])
    if label=='candidate': assert counts[1]==counts[0]
installed.SelectNFrame=orig
```

</details>

<details><summary>keep_last_distinct.py — independent extension</summary>

```python
"""Source-pinned extension: unique full keys, so keep mode cannot change membership."""
from verify import module, installed
import pandas as pd
import numpy as np
import itertools,json
rng=np.random.default_rng(19)
orig=installed.SelectNFrame
base,cand=module('base'),module('candidate')
results={}
for dtype,pattern,width,seed in itertools.product(
        ['float64','Float64','Int64','datetime64[ns]'],
        ['missing_first','missing_second','all_missing_first','control'],
        [2,3],range(4)):
    if pattern=='missing_second' and width==2: continue
    vals=rng.integers(0,4,(7,width-1)).astype(float)
    if pattern=='missing_first': vals[0:4,0]=np.nan
    if pattern=='missing_second': vals[1:5,1]=np.nan
    if pattern=='all_missing_first': vals[:,0]=np.nan
    data={f'k{i}':pd.Series(vals[:,i],dtype=dtype) if dtype!='datetime64[ns]' else pd.to_datetime(vals[:,i],unit='D') for i in range(width-1)}
    data['tie']=rng.permutation(np.arange(7))
    df=pd.DataFrame(data)
    df['row_id']=np.arange(len(df));df.index=[0,0,1,1,2,2,3]
    cols=list(df.columns[:-1])
    for method,n in itertools.product(('nlargest','nsmallest'),(1,2,4,6,7)):
      expected=df.sort_values(cols,ascending=method=='nsmallest').head(n).row_id.tolist()
      # Both first/all were evaluated previously on wider fixtures. Here
      # the additional keep="last" case has strictly distinct full keys.
      bucket=results.setdefault(pattern,dict(total=0,base=0,candidate=0,base_errors=0,candidate_errors=0))
      bucket['total']+=1
      for name,m in [('base',base),('candidate',cand)]:
        installed.SelectNFrame=m.SelectNFrame
        try:
          got=getattr(df,method)(n,cols,keep='last').row_id.tolist()
          bucket[name]+=got==expected
        except Exception:
          bucket[name+'_errors']+=1
installed.SelectNFrame=orig
print('pandas',pd.__version__,'numpy',np.__version__)
print(json.dumps(results,sort_keys=True))
assert all(b['candidate']==b['total'] for b in results.values())
```

</details>

<details><summary>Recorded output</summary>

```text
{'leading': {'total': 1152, 'base_match': 784, 'candidate_match': 1152, 'base_errors': 96, 'candidate_errors': 0, 'base_key_match': 784, 'candidate_key_match': 1152}, 'middle': {'total': 1152, 'base_match': 974, 'candidate_match': 1152, 'base_errors': 48, 'candidate_errors': 0, 'base_key_match': 974, 'candidate_key_match': 1152}, 'allmissing': {'total': 1152, 'base_match': 405, 'candidate_match': 1152, 'base_errors': 192, 'candidate_errors': 0, 'base_key_match': 405, 'candidate_key_match': 1152}, 'none': {'total': 1152, 'base_match': 1152, 'candidate_match': 1152, 'base_errors': 0, 'candidate_errors': 0, 'base_key_match': 1152, 'candidate_key_match': 1152}}
pandas 3.1.2 numpy 2.5.5
{"all_missing_first": {"base": 64, "base_errors": 64, "candidate": 320, "candidate_errors": 0, "total": 320}, "control": {"base": 320, "base_errors": 0, "candidate": 320, "candidate_errors": 0, "total": 320}, "missing_first": {"base": 192, "base_errors": 32, "candidate": 320, "candidate_errors": 0, "total": 320}, "missing_second": {"base": 137, "base_errors": 0, "candidate": 160, "candidate_errors": 0, "total": 160}}
```

</details>

Limitations: CPU fixture evaluation only; no full compiled development checkout or pytest suite, no broad guarantee for other pandas versions, and no general claim about ordering when all final keys tie. In the older pandas 2.2.3 environment with the same fetched source, the initial candidate had 4,574/4,608 exact row-order matches; remaining tied-order differences were not addressed. This note is independent research, and upstream maintainers decide whether and how to adopt changes.
