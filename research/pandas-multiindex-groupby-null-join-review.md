# pandas MultiIndex null joins: set_index versus groupby-created levels

**Independent source-pinned validation, December 31, 2026.** Related to existing issues [#73398](https://github.com/pandas-dev/pandas/issues/73398) and [#73401](https://github.com/pandas-dev/pandas/issues/73401), and the open [PR #73402](https://github.com/pandas-dev/pandas/pull/73402) by another contributor. This work is not a submitted upstream patch, a merge, or an assertion of authorship for the existing work.

## Question

A multi-column left join should match missing keys when the corresponding right key is missing, under pandas' documented null-equality merge semantics. The newer report #73401 indicates a different representation problem when the right MultiIndex originates from groupby(dropna=False). Does the existing proposed correction for set_index-created MultiIndexes also resolve the groupby-generated case, and is merging flattened columns an adequate fallback?

## Environment and method

Python 3.12.16, NumPy 2.6.0, pandas 3.1.2. The actual installed `_get_multiindex_indexer` function is AST-identical to the corresponding function from main [ca0c74c](https://github.com/pandas-dev/pandas/commit/ca0c74c5590ae3aa8880adb0700d741973a5d02f). Extract the replacement helper function unchanged from existing PR head [dc6735e](https://github.com/pandas-dev/pandas/pull/73402/commits/dc6735ee56c97bc067261f0018adef7f9cd3328c) and temporarily substitute only that helper in the installed package's merge module. This isolates the changed numerical/path logic without claiming a full PR build or CI run. The original function is restored after the experiment.

Use six key-dtype pairs incorporating strings, object, nullable Int64/UInt64, boolean, float64, and datetime64[ns]. UInt64 includes adjacent values above 2^63. Test mixed keys, all-null first or second levels, nonmissing controls, and left-only nulls; fixed-seed duplicate source records are aggregated with an independent Python dictionary. Every left table probes its full small key universe plus duplicate key probes, identified by unique probe IDs. Three right-index construction methods (set_index, sorted groupby, unsorted groupby) and both join sort settings are tested. The oracle is independent from pandas join: raw tuple keys use the same None sentinel for missing, and expected payloads are exact integer sums. Verify the right aggregation and key uniqueness separately before joining.

Four methods: released baseline join; pinned PR helper join; column merge after reset_index; and schema-aligned column merge after reset_index and explicit conversion **only to the known original matching key dtypes**, not arbitrary coercion.

## Results

1800 fixtures and 46,080 unique probe results per method, 184,320 expected probe-method comparisons. Both executions produced identical results, with 10,800 assertions per run (oracle aggregation, uniqueness, accounting, schema-aligned agreement). The match counts below exclude every probe in any fixture that raises or loses cardinality; the exception counts are numbers of fixtures, shown separately in parentheses.

| Right construction | Fixtures | Probe rows | Baseline matches (raises) | Pinned PR matches (raises) | Flat merge matches (raises) | Schema-aligned merge matches (raises) |
|---|---:|---:|---:|---:|---:|---:|
| groupby-sorted | 600 | 15360 | 13628 (20) | 13628 (20) | 14780 (20) | 15360 (0) |
| groupby-unsorted | 600 | 15360 | 13102 (20) | 13102 (20) | 14780 (20) | 15360 (0) |
| set-index | 600 | 15360 | 6752 (314) | 15360 (0) | 15360 (0) | 15360 (0) |
| Total | 1800 | 46080 | 33482 (354) | 42090 (40) | 44920 (40) | 46080 (0) |

The existing PR corrected all 600 set-index fixtures and every probe in that construction. It did **not** change the observed groupby-created index failures on this test grid. In the unsorted groupby mixed-key case, some output values were assigned to a probe with no matching key, not merely dropped. This is consistent with #73401 being a distinct representation case: the PR changes logic when a missing right index code is -1, whereas groupby(dropna=False) can materialize a missing value in an index level with a nonnegative code.

The plain reset-index merge matched every completed fixture but raised in 40 fixtures with an all-null object key created by groupby (different inferred key dtype). Explicitly restoring the known original matching key schema before the column merge resolved these exceptions on the tested data, including the high UInt64 controls. This is a narrowly scoped public-API workaround, **not** a general rule that casting one table to another's dtype is always lossless.

## Limits

The tests concern left joins on unique aggregated right key tuples and a single declared null-equality contract; they do not validate many-to-many joins, all engine backends, output index/order/dtype preservation, arbitrary cross-dtype conversion, or a full upstream build. SQL systems usually have a different NULL matching contract. The schema-aligned fallback should only be used after verifying the intended key schema and precise dtype preservation. The existing PR author and issue reporters retain credit; a follow-up should be coordinated under the [pandas contribution rules](https://pandas.pydata.org/docs/dev/development/contributing.html#automated-contributions-policy), not submitted as a competing PR.

Source: [pandas merge reference](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html) (null keys match each other); [groupby reference](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html) (dropna controls whether missing keys form a group).

## Replay

Retrieve the two exact pinned files `pandas/core/reshape/merge.py` with Git and save them as /tmp/pandas-join-main.py and /tmp/pandas-join-pr.py. Install pandas 3.1.2 and NumPy 2.6.0 in an isolated environment, run the following script twice, and compare JSON. The original library helper is never overwritten on disk; the replacement is process-local.

```python
import ast, importlib, inspect, sys, json, random, warnings
from collections import defaultdict
import numpy as np, pandas as pd
m=importlib.import_module("pandas.core.reshape.merge")
original=m._get_multiindex_indexer
def loadfn(path):
    fn=next(x for x in ast.parse(open(path).read()).body if isinstance(x,ast.FunctionDef) and x.name=="_get_multiindex_indexer")
    env=vars(m).copy()
    exec(compile(ast.Module(body=[ast.parse("from __future__ import annotations").body[0],fn],type_ignores=[]),path,"exec"),env)
    return env["_get_multiindex_indexer"],fn
base,base_ast=loadfn("/tmp/pandas-join-main.py")
candidate,_=loadfn("/tmp/pandas-join-pr.py")
assert ast.dump(base_ast)==ast.dump(ast.parse(inspect.getsource(original)).body[0])

def choices(dt):
    return [None,0,1] if dt=="boolean" else [None,0,1,2,3]
def encode(x,dt):
    if x is None:return None
    if dt in ("string","object"):return "k"+str(x)
    if dt=="datetime64[ns]":return pd.Timestamp("2022-01-01")+pd.Timedelta(days=x)
    if dt=="UInt64":return 2**63+x
    if dt=="boolean":return bool(x)
    return x
def frame(records,dtypes,payload,name):
    return pd.DataFrame({"a":pd.Series([encode(r[0],dtypes[0]) for r in records],dtype=dtypes[0]),
                         "b":pd.Series([encode(r[1],dtypes[1]) for r in records],dtype=dtypes[1]),
                         name:payload})
def run():
    rng=random.Random(73401); stats=defaultdict(lambda:defaultdict(int)); examples=[]
    checks=0; fixtures=0
    def check(x):
        nonlocal checks
        checks+=1; assert x
    def canonical(v):return None if pd.isna(v) else v
    def verify(df,expected):
        if len(df)!=len(expected) or df["probe"].nunique()!=len(expected):return None
        actual={int(pid):canonical(v) for pid,v in zip(df["probe"],df["value"])}
        return sum(actual.get(i,"ABSENT")!=v for i,v in enumerate(expected))
    pairs=[("string","Int64"),("object","float64"),("Int64","datetime64[ns]"),
           ("datetime64[ns]","Int64"),("UInt64","string"),("boolean","Int64")]
    try:
      for dtypes in pairs:
        universe=[(a,b) for a in choices(dtypes[0]) for b in choices(dtypes[1])]
        for regime in ("mixed","all-null-first","all-null-second","nonmissing","left-only-null"):
          for rep in range(10):
            pool=[r for r in universe if ((regime=="mixed") or
              (regime=="all-null-first" and r[0] is None) or
              (regime=="all-null-second" and r[1] is None) or
              (regime in ("nonmissing","left-only-null") and None not in r))]
            chosen=rng.sample(pool,min(len(pool),8))
            if regime=="mixed" and all(None not in r for r in chosen): chosen[0]=(None,0)
            oracle={}
            raw=[]
            for j,key in enumerate(chosen):
                for p in range(1+((j+rep)%3)):
                    val=(j+1)*101+p*7
                    raw.append((key,val)); oracle[key]=oracle.get(key,0)+val
            rng.shuffle(raw)
            # Include all possible null/non-null keys; add repeated probes.
            probes=universe.copy()
            if regime=="nonmissing":probes=[r for r in probes if None not in r]
            probes+=rng.choices(probes,k=4);rng.shuffle(probes)
            left=frame(probes,dtypes,list(range(len(probes))),"probe")
            expect=[oracle.get(key) for key in probes]
            rawdf=frame([r[0] for r in raw],dtypes,[r[1] for r in raw],"value")
            direct=frame(list(oracle),dtypes,list(oracle.values()),"value").set_index(["a","b"])
            for build in ("set-index","groupby-sorted","groupby-unsorted"):
              right=direct if build=="set-index" else rawdf.groupby(["a","b"],sort=build=="groupby-sorted",dropna=False,observed=True)["value"].sum().to_frame()
              ref_keys={(canonical(encode(k[0],dtypes[0])),canonical(encode(k[1],dtypes[1]))):v for k,v in oracle.items()}
              actual_keys={(canonical(a),canonical(b)):int(v) for a,b,v in right.reset_index().itertuples(index=False,name=None)}
              check(ref_keys==actual_keys); check(right.index.is_unique)
              for sort in (False,True):
                group=build+"/"+regime
                d=stats[group];d["fixtures"]+=1;d["probes"]+=len(expect);fixtures+=1
                for method,func in (("baseline",original),("pinned_pr",candidate),("column_merge",original),("schema_merge",original)):
                    m._get_multiindex_indexer=func
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            if method in ("column_merge","schema_merge"):
                                flat=right.reset_index()
                                if method=="schema_merge":flat=flat.astype({"a":left["a"].dtype,"b":left["b"].dtype})
                                df=left.merge(flat,on=["a","b"],how="left",sort=sort)
                            else:df=left.join(right,on=["a","b"],how="left",sort=sort)
                        mismatch=verify(df,expect)
                        if mismatch is None:
                            d[method+"_cardinality_fail"]+=1
                            d[method+"_wrong_rows"]+=len(expect)
                        else:
                            d[method+"_wrong_rows"]+=mismatch
                            d[method+"_matched_rows"]+=len(expect)-mismatch
                            d[method+"_correct_fixtures"]+=int(mismatch==0)
                        if method=="pinned_pr" and mismatch and len(examples)<5:
                            wrong=next((int(r.probe),canonical(r.value),expect[int(r.probe)]) for r in df.itertuples() if canonical(r.value)!=expect[int(r.probe)])
                            examples.append({"dtypes":dtypes,"build":build,"regime":regime,"sort":sort,"wrong":wrong})
                    except Exception as exc:
                        d[method+"_raises"]+=1
                        d[method+"_exception_"+type(exc).__name__]+=1
                        d[method+"_wrong_rows"]+=len(expect)
                    check(d[method+"_matched_rows"]+d[method+"_wrong_rows"]==d["probes"])
                    if method=="schema_merge":check(d[method+"_correct_fixtures"]==d["fixtures"])
    finally:m._get_multiindex_indexer=original
    return {"python":sys.version.split()[0],"numpy":np.__version__,"pandas":pd.__version__,
      "checks":checks,"fixtures":fixtures,"stats":{k:dict(v) for k,v in stats.items()},"examples":examples}
if __name__=="__main__":print(json.dumps(run(),sort_keys=True,indent=2))

```
