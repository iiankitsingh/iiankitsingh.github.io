# Composite-key joins with missing values: pandas versus SQLite

**Scope:** Independent reproducible data-engineering experiment, not a defect report or upstream contribution. Python 3.12.16, pandas 2.2.3, NumPy 2.3.5, SQLite 3.55.0.

Pandas can match missing keys while ordinary SQL equality does not match NULLs. SQLite supports explicitly null-safe IS NOT DISTINCT FROM. Compare 100 random fixtures (five missing-value probabilities, 20 seeds), four edge fixtures, duplicate composite keys, three pandas dtypes (Int64, float64, object mixed None/pd.NA/np.nan), four join types. Preserve event identifiers and payloads. Independent nested-loop reference and frequency multiplicity formula.

A SQL-compatible pandas alternative uses a temporary discriminator: complete keys 0; incomplete left keys 1; incomplete right keys 2. Merge on composite key and discriminator, then drop discriminator. This retains unmatched incomplete records for outer joins.

## Results

104 fixtures, 4776 source rows, 3328 exact multiset checks per pass, 318024 output-row observations. Two passes identical. All native pandas matched null-safe SQLite; discriminator matched ordinary SQLite equality for every tested configuration.

| Missing probability per component | SQL inner matches | Pandas inner matches | SQL full outer rows | Pandas full outer rows |
|---:|---:|---:|---:|---:|
| 0% | 558 | 558 | 826 | 826 |
| 10% | 376 | 423 | 851 | 825 |
| 30% | 129 | 461 | 911 | 874 |
| 70% | 4 | 2584 | 910 | 2828 |
| 100% | 0 | 12397 | 986 | 12397 |

Missing matching may reduce total outer rows (one-to-one consolidates unmatched pairs) or increase multiplicity (many-to-many). Decide whether missing keys signify unknowns or matching categories, and validate event identifiers and multiplicities. Do not simply drop incomplete keys before outer joins. Limits: synthetic integer-valued keys, explicit SQL NULL, single versions; no cross-database generalization, implicit coercion, collation, nonfinite nonmissing keys, or performance measurement.

Primary refs: [pandas merge](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.DataFrame.merge.html), [SQLite expressions](https://www.sqlite.org/lang_expr.html), [SQLite SELECT](https://www.sqlite.org/lang_select.html).

## Reproduce

Save audit.py, run python3 audit.py. In-memory SQLite with synthetic data.

```python
import platform, random, sqlite3, hashlib
from collections import Counter, defaultdict
from itertools import product
import numpy as np
import pandas as pd

SEEDS=range(20261230,20261250)
RATES=(0.,.1,.3,.7,1.)
HOWS=("inner","left","right","outer")
DTYPES=("Int64","float64","object")
KEYS=["k1","k2"]
SQL_HOW={"inner":"INNER","left":"LEFT","right":"RIGHT","outer":"FULL OUTER"}
COLS=["lid","rid","k1","k2","lp","rp"]

def fixture(seed, rate):
    rng=random.Random(seed)
    def side(start,prefix):
        return [(start+i, None if rng.random()<rate else rng.randrange(4),
                 None if rng.random()<rate else rng.randrange(5),f"{prefix}{i}")
                for i in range(rng.randrange(12,36))]
    return side(1000,"left-"),side(2000,"right-")

def dataframe(rows,name,dtype):
    df=pd.DataFrame(rows,columns=[name+"id",*KEYS,name+"p"])
    df[name+"id"]=df[name+"id"].astype("Int64")
    for j,k in enumerate(KEYS):
        if dtype=="object":
            markers=(None,pd.NA,np.nan)
            df[k]=pd.Series([markers[(i+j)%3] if row[j+1] is None else row[j+1]
                             for i,row in enumerate(rows)],dtype="object")
        else:
            df[k]=df[k].astype(dtype)
    return df

def clean(v):
    return None if pd.isna(v) else v

def bag(rows):
    return Counter(tuple(clean(v) for v in row) for row in rows)

def oracle(left,right,how,null_safe):
    out=[]
    matched_right=set()
    for lid,lk1,lk2,lp in left:
        matched=False
        for rid,rk1,rk2,rp in right:
            same=(lk1,lk2)==(rk1,rk2)
            if same and (null_safe or (lk1 is not None and lk2 is not None)):
                out.append((lid,rid,lk1,lk2,lp,rp))
                matched=True
                matched_right.add(rid)
        if not matched and how in ("left","outer"):
            out.append((lid,None,lk1,lk2,lp,None))
    if how in ("right","outer"):
        out +=[(None,rid,k1,k2,None,rp) for rid,k1,k2,rp in right
               if rid not in matched_right]
    return Counter(out)

def counts_formula(left,right,how,null_safe):
    l=Counter((k1,k2) for _,k1,k2,_ in left)
    r=Counter((k1,k2) for _,k1,k2,_ in right)
    total=0
    for k in l.keys()|r.keys():
        a,b=l[k],r[k]
        allowed=(null_safe or None not in k)
        if a and b and allowed:
            total+=a*b
        else:
            if how in ("left","outer"): total+=a
            if how in ("right","outer"): total+=b
    return total

def sql_rows(con,how,null_safe):
    op="IS NOT DISTINCT FROM" if null_safe else "="
    sql=(f"SELECT lid,rid,COALESCE(l.k1,r.k1),COALESCE(l.k2,r.k2),lp,rp "
         f"FROM l {SQL_HOW[how]} JOIN r ON l.k1 {op} r.k1 AND l.k2 {op} r.k2")
    return Counter(con.execute(sql))

def sql_style_merge(left,right,how):
    tag="__missing_side"
    assert tag not in left.columns and tag not in right.columns
    l=left.assign(**{tag:np.where(left[KEYS].isna().any(axis=1),1,0)})
    r=right.assign(**{tag:np.where(right[KEYS].isna().any(axis=1),2,0)})
    return l.merge(r,on=[*KEYS,tag],how=how).drop(columns=tag)

def run():
    print("Python",platform.python_version(),"pandas",pd.__version__,
          "NumPy",np.__version__,"SQLite",sqlite3.sqlite_version)
    agg=defaultdict(Counter)
    digest=hashlib.sha256()
    case_count=0
    comparisons=0
    row_observations=0
    records=0
    edges=[
        ([(1000,None,1,"L0"),(1001,None,1,"L1"),(1002,2,3,"L2")],
         [(2000,None,1,"R0"),(2001,None,1,"R1"),(2002,None,1,"R2"),(2003,2,3,"R3")]),
        ([],[(2000,None,None,"R0"),(2001,0,0,"R1")]),
        ([(1000,None,None,"L0"),(1001,0,0,"L1")],[]),
        ([],[]),
    ]
    cases=[(str(rate),*fixture(seed,rate)) for rate,seed in product(RATES,SEEDS)]
    cases += [("edge",*x) for x in edges]
    for label,left,right in cases:
        case_count+=1
        records+=len(left)+len(right)
        con=sqlite3.connect(":memory:")
        con.execute("CREATE TABLE l(lid INTEGER,k1 INTEGER,k2 INTEGER,lp TEXT)")
        con.execute("CREATE TABLE r(rid INTEGER,k1 INTEGER,k2 INTEGER,rp TEXT)")
        con.executemany("INSERT INTO l VALUES(?,?,?,?)",left)
        con.executemany("INSERT INTO r VALUES(?,?,?,?)",right)
        variants=[(dataframe(left,"l",dt),dataframe(right,"r",dt)) for dt in DTYPES]
        for how in HOWS:
            expected={s:oracle(left,right,how,s) for s in (False,True)}
            for s in (False,True):
                size=sum(expected[s].values())
                assert size==counts_formula(left,right,how,s)
                got=sql_rows(con,how,s)
                assert got==expected[s],(label,how,s)
                comparisons+=1
                row_observations+=size
            for l,r in variants:
                native=l.merge(r,on=KEYS,how=how)
                fixed=sql_style_merge(l,r,how)
                assert bag(native[COLS].itertuples(index=False,name=None))==expected[True]
                assert bag(fixed[COLS].itertuples(index=False,name=None))==expected[False]
                comparisons+=2
                row_observations+=len(native)+len(fixed)
            c=agg[label,how]
            for s,name in ((False,"sql"),(True,"safe")):
                rows=expected[s]
                c[name]+=sum(rows.values())
                c[name+"_matched"]+=sum(n for row,n in rows.items()
                                         if row[0] is not None and row[1] is not None)
                c[name+"_left_only"]+=sum(n for row,n in rows.items() if row[1] is None)
                c[name+"_right_only"]+=sum(n for row,n in rows.items() if row[0] is None)
            digest.update(repr((label,how,list(expected[False].items()),
                                list(expected[True].items()))).encode())
        con.close()
    print("fixtures",case_count,"source rows",records,"bag comparisons",comparisons,
          "result rows compared",row_observations,"manifest",digest.hexdigest())
    print("missing probability per component,join,sql_rows,pandas_rows,sql_matched,pandas_matched,sql_left_only,pandas_left_only,sql_right_only,pandas_right_only")
    for label in [str(x) for x in RATES]+["edge"]:
        for how in HOWS:
            c=agg[label,how]
            print(label,how,c["sql"],c["safe"],c["sql_matched"],c["safe_matched"],
                  c["sql_left_only"],c["safe_left_only"],c["sql_right_only"],c["safe_right_only"],sep=",")
    return digest.hexdigest(), agg

if __name__=="__main__":
    a=run()
    b=run()
    assert a==b
    print("All comparisons and repeat manifest passed")
```

Selected executed output:

```text
Python 3.12.16 pandas 2.2.3 NumPy 2.3.5 SQLite 3.55.0
fixtures 104 source rows 4776 bag comparisons 3328 result rows compared 318024 manifest 39fcd6ebb8e92a15e228ccc897fc2cf27a3fb7620426fe8c3f92e226e8c34821
missing probability per component,join,sql_rows,pandas_rows,sql_matched,pandas_matched,sql_left_only,pandas_left_only,sql_right_only,pandas_right_only
0.0,inner,558,558,558,558,0,0,0,0
0.0,outer,826,826,558,558,157,157,111,111
0.1,inner,376,423,376,423,0,0,0,0
0.1,outer,851,825,376,423,258,219,217,183
0.3,inner,129,461,129,461,0,0,0,0
0.3,outer,911,874,129,461,390,210,392,203
0.7,inner,4,2584,4,2584,0,0,0,0
0.7,outer,910,2828,4,2584,485,145,421,99
1.0,inner,0,12397,0,12397,0,0,0,0
1.0,outer,986,12397,0,12397,489,0,497,0
edge,inner,1,7,1,7,0,0,0,0
edge,outer,10,11,1,7,4,2,5,2
All comparisons and repeat manifest passed
```
