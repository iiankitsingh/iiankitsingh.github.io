# Decreasing-index variable-offset rolling boundary audit

December 30, 2026 (IST). Independent replication of [pandas issue #73387](https://github.com/pandas-dev/pandas/issues/73387), reported by [Bulquerque](https://github.com/Bulquerque). Their issue is open and Needs Triage. No upstream PR or comment has been submitted; the issue reporter's priority and attribution are preserved.

## Method

For a monotonic timestamp series, a trailing rolling window in traversal order includes only positions up to the current observation. On increasing indexes its outer boundary is t − offset; on decreasing indexes it is t + offset. The earlier-in-traversal (outer) edge is included for closed="left" or "both", while the current edge is included for "right" or "both". A direct prefix-membership reference uses explicit timestamp comparisons and sums the chosen synthetic values. It uses pandas timestamp-offset arithmetic but not the indexer's boundary selection.

Four unique timestamp patterns (three consecutive business dates, twelve consecutive calendar dates with weekends, ten business dates, and eight irregular dates), both ordering directions, three offsets (one and two BusinessDays and a two-day DateOffset), four closure settings and two min_periods settings (0 and 1) give 192 rolling-series evaluations and 1,584 individual output values per environment. The distinct versions tested: pandas 2.2.3 with NumPy 2.3.5, and pandas 3.1.2 with NumPy 2.5.5. Python 3.12.16, Linux x86-64. Two runs per environment produced byte-identical summary output. Both versions produced the same counts.

## Results per version

| Direction / closure | Configurations | Entire series correct | Values matching reference |
|---|---:|---:|---:|
| Increasing, all closures | 96 | 96 | 792/792 |
| Decreasing, left | 24 | 0 | 68/198 |
| Decreasing, both | 24 | 0 | 68/198 |
| Decreasing, right | 24 | 24 | 198/198 |
| Decreasing, neither | 24 | 24 | 198/198 |
| **Total** | **192** | **144** | **1,324/1,584** |

Exactly 260 values per version differ from the direct oracle (520 across both versions; 3,168 value observations total). The mismatch is limited to the two configurations of closure that include the outer boundary. For decreasing indexes, the mismatch counts by offset are BusinessDay(1): 100/264 values; BusinessDay(2): 88/264; DateOffset(days=2): 72/264. The date-offset result shows the reported behavior is not limited to business-day offsets in these fixtures.

The three-date example, with min_periods=0 and values [1,2,3], gives [0,0,0] rather than [0,1,2] for left closure. Both closure gives [1,2,3] instead of [1,3,5]. Right and neither agree with the reference.

The experiment expands the original report across different offsets, weekend/irregular inputs, two minimum-period settings and two released dependency combinations. It does not test duplicate timestamps, time-zone/DST behavior, missing input values, different rolling reductions, a proposed patch, or the current development branch. It is not a new discovery or merged fix.

## Reproduce

Save as `audit.py` and use the stated pandas/NumPy versions in isolated environments, running `python audit.py` twice each. Inputs are deterministic synthetic dates and values.

```python
import json, platform
import numpy as np
import pandas as pd
from pandas.api.indexers import VariableOffsetWindowIndexer

# Direct prefix-membership oracle. Window endpoints are defined in traversal
# order, so "left" includes the earlier (outer) endpoint even for decreasing data.
def expected(index, values, offset, closed, min_periods, descending):
    out=[]
    for i,t in enumerate(index):
        outer=t+offset if descending else t-offset
        selected=[]
        for j,v in enumerate(index[:i+1]):
            outside=(v>outer if descending else v<outer)
            if outside or (v==outer and closed not in ("left","both")):
                continue
            if v==t and closed not in ("right","both"):
                continue
            selected.append(values[j])
        out.append(sum(selected) if len(selected)>=min_periods else np.nan)
    return np.array(out,dtype=float)

patterns={
    "report":pd.date_range("2020-01-06",periods=3),
    "daily":pd.date_range("2020-01-01",periods=12),
    "business":pd.bdate_range("2020-01-01",periods=10),
    "irregular":pd.to_datetime(["2020-01-02","2020-01-03","2020-01-05",
                               "2020-01-06","2020-01-07","2020-01-09","2020-01-13","2020-01-14"]),
}
offsets={"BD1":pd.offsets.BusinessDay(1),"BD2":pd.offsets.BusinessDay(2),
         "DO2":pd.DateOffset(days=2)}
rows=[]
for name,base in patterns.items():
    for desc in [False,True]:
        index=base[::-1] if desc else base
        values=np.arange(1,len(index)+1,dtype=float)
        for label,offset in offsets.items():
            for closed in ["left","right","both","neither"]:
                for mp in [0,1]:
                    exp=expected(index,values,offset,closed,mp,desc)
                    win=VariableOffsetWindowIndexer(index=index,offset=offset)
                    obs=pd.Series(values,index=index).rolling(win,closed=closed,min_periods=mp).sum().to_numpy()
                    matches=(obs==exp)|(np.isnan(obs)&np.isnan(exp))
                    rows.append(dict(name=name,desc=desc,offset=label,closed=closed,mp=mp,
                                     n=len(index),matches=int(matches.sum()),
                                     observed=obs.tolist(),expected=exp.tolist()))
def summary(rs):
    return dict(configs=len(rs),passing_configs=sum(r["matches"]==r["n"] for r in rs),
                rows=sum(r["n"] for r in rs),matching_rows=sum(r["matches"] for r in rs))
result=dict(python=platform.python_version(),arch=platform.machine(),pandas=pd.__version__,numpy=np.__version__,
            all=summary(rows),ascending=summary([r for r in rows if not r["desc"]]),
            descending=summary([r for r in rows if r["desc"]]),
            by_closed={c:summary([r for r in rows if r["desc"] and r["closed"]==c]) for c in ["left","right","both","neither"]},
            by_offset={o:summary([r for r in rows if r["desc"] and r["offset"]==o]) for o in offsets},
            example=[r for r in rows if r["name"]=="report" and r["desc"] and r["offset"]=="BD1" and r["mp"]==0])
print(json.dumps(result,sort_keys=True,indent=2))

```
