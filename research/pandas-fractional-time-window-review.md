# Fractional time windows on coarse pandas indexes: source-pinned comparison

**Independent numerical validation, 31 December 2026.** This is not an upstream patch, review submission, merged contribution or endorsement. The issue and existing fixes belong to their respective authors.

## Question

Does converting a time window or exponential half-life to a coarse index's integer unit preserve the statistical operation? [pandas issue #73323](https://github.com/pandas-dev/pandas/issues/73323) (harshil-sanghvi) describes truncation. Two existing open proposals were examined without opening a duplicate PR:

- [PR #73324](https://github.com/pandas-dev/pandas/pull/73324), Aayush-Raj-01, head `21cb5dc33ba64921b994ab3438e1f0fddd8cf5b9`.
- [PR #73331](https://github.com/pandas-dev/pandas/pull/73331), harshil-sanghvi, head `7ee61f5a10ca337662a3adb85d2d97902a4fb5db`.
- Both report base `e398c4f39b69f77267604d3497d8a5d25175c459`.

## Method

Python 3.12.16, pandas 3.1.2, NumPy 2.6.0. The installed `Rolling._validate` and `_calculate_deltas` ASTs matched the pinned base. The two corresponding Python bodies were extracted from public Git revisions and swapped only in the experiment process; the native indexer, aggregation kernels and dependencies remained those of the installed release. Standalone extraction makes zero-argument `super()` explicit and preserves deferred annotations. This is **not** a full PR build or full CI run.

For each index kind, 1,224 deterministic fixtures: three coarse units (s/ms/us), increasing and decreasing indexes, twelve regular or irregular 12-point sequences per unit/direction, seventeen positive window widths (five integral, twelve fractional). Rolling sum tested every combination of center and four endpoint closures. Independent exact integer-nanosecond comparisons select rows without relying on pandas window conversion; empty windows expect NaN. The increasing datetime fixtures additionally test adjusted EWM using independent elapsed-time exponential weights and `math.fsum`. Values are synthetic small signed integers. Rolling compares exact values; EWM uses absolute and relative tolerance 2e-12.

## Results

Pointwise matches, including expected empty-window NaNs:

| Index or operation | Window/half-life | Release / pinned base | PR #73324 | PR #73331 |
|---|---|---:|---:|---:|
| Datetime rolling | integral | 34,560/34,560 | 34,560/34,560 | 34,560/34,560 |
| Datetime rolling | fractional | 68,392/82,944 | 82,944/82,944 | 82,944/82,944 |
| Datetime EWM | integral | 2,160/2,160 | 2,160/2,160 | 2,160/2,160 |
| Datetime EWM | fractional | 468/5,184 | 5,184/5,184 | 5,184/5,184 |
| Period rolling | integral | 34,560/34,560 | 34,560/34,560 | 34,560/34,560 |
| Period rolling | fractional | 68,392/82,944 | 82,944/82,944 | 68,392/82,944 |
| Total | | 208,532/242,352 | 242,352/242,352 | 227,800/242,352 |

All four methods (release, base, two proposed paths) ran **969,408 pointwise comparisons per run**, with two identical complete runs. No calls raised in either completed run. PR #73324 fixes the additional period-index behavior in this grid; #73331 explicitly excludes period handling and does not regress it. Both preserve all integral-window controls. This evidence distinguishes scope, not author quality or merge readiness.

A quarter-second centered period window on integer-second observations illustrates the distinction: exactly the current observation belongs inside either endpoint convention, yet the released path and #73331 select an empty window for some closures. For time-weighted statistics, fractional half-life changes decay continuously; treating 1.5 seconds as 1 second makes a different estimator even though the observation timestamps are whole seconds.

## Limitations

Unique monotonic values close to the epoch, fixed tick period frequencies s/ms/us, no missing observations, no duplicate timestamp semantics, no timezone transitions, no non-fixed periods, no groupby windows, no `adjust=False`, no large absolute timestamp precision claims. Equal sums can mask individual row-selection differences, so the reported metric is output agreement, not proof of universal membership correctness. The source extraction cannot establish integration or build success. PRs were open when inspected.

## Replay

In a clean scratch git directory, fetch the exact source revisions and install the pinned release into a virtual environment. Save the Python block as `study.py` and run it twice; diff the output. No credentials are required.

```sh
git init
git fetch --depth=1 --filter=blob:none https://github.com/pandas-dev/pandas.git refs/pull/73324/head:refs/remotes/review/pr24 refs/pull/73331/head:refs/remotes/review/pr31 e398c4f39b69f77267604d3497d8a5d25175c459
python -m venv .venv
.venv/bin/pip install pandas==3.1.2 numpy==2.6.0
.venv/bin/python study.py > run1.txt
.venv/bin/python study.py > run2.txt
diff -u run1.txt run2.txt
```

```python
import ast, collections, inspect, math, subprocess, textwrap, warnings
import numpy as np
import pandas as pd
from pandas.core.window import rolling, ewm
from pandas.core.window.rolling import Rolling
BASE="e398c4f39b69f77267604d3497d8a5d25175c459"
P24="21cb5dc33ba64921b994ab3438e1f0fddd8cf5b9"
P31="7ee61f5a10ca337662a3adb85d2d97902a4fb5db"
def read(rev,mod):
    return ast.parse(subprocess.check_output(["git","show",f"{rev}:pandas/core/window/{mod}.py"],text=True))
def function(tree,name,cls=None):
    if cls:
        tree=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==cls)
    return next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
def compile_node(node,ns):
    for call in ast.walk(node):
        if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=="super" and not call.args:
            call.args=[ast.Name(id="Rolling",ctx=ast.Load()),ast.Name(id="self",ctx=ast.Load())]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),node],type_ignores=[])),"<pinned-source>","exec"),ns)
    return ns[node.name]
r0=Rolling._validate
e0=ewm._calculate_deltas
for f,t,name,cls in [(r0,read(BASE,"rolling"),"_validate","Rolling"),(e0,read(BASE,"ewm"),"_calculate_deltas",None)]:
    print("source identity",name,ast.dump(ast.parse(textwrap.dedent(inspect.getsource(f))).body[0])==ast.dump(function(t,name,cls)))
def patch(rev):
    tr=read(rev,"rolling")
    te=read(rev,"ewm")
    nr=vars(rolling).copy()
    ne=vars(ewm).copy()
    if rev==P24:
        const=next(x for x in tr.body if isinstance(x,ast.AnnAssign) and isinstance(x.target,ast.Name) and x.target.id=="_NANOS_PER_TIME_UNIT")
        exec(compile(ast.Module(body=[const],type_ignores=[]),"<constant>","exec"),nr)
        compile_node(function(tr,"_window_size_from_time_offset"),nr)
    return compile_node(function(tr,"_validate","Rolling"),nr),compile_node(function(te,"_calculate_deltas"),ne)
patches={"release":(r0,e0),"base":patch(BASE),"pr24":patch(P24),"pr31":patch(P31)}
rng=np.random.default_rng(73323)
# Nanosecond integer widths exactly representable. Unique monotonic index points.
scale={"s":10**9,"ms":10**6,"us":10**3}
widths=[(a,b) for a,b in [(1,4),(1,2),(3,4),(1,1),(5,4),(3,2),(7,4),(2,1),(9,4),(5,2),(11,4),(3,1),(7,2),(4,1),(19,4),(5,1),(27,4)]]
# Deterministic spacing and nonconstant signed integer values.
fixtures=[]
for unit,k in scale.items():
    for direction in [1,-1]:
        for j in range(12):
            ticks=np.r_[0,np.cumsum(rng.integers(1,5,size=11))]*direction
            vals=rng.integers(-10,11,size=12).astype(float)
            if j==0: ticks=np.arange(12)*direction
            for a,b in widths:
                ns=k*a//b
                idx=pd.to_datetime(ticks,unit=unit).as_unit(unit)
                fixtures.append((unit,direction,j,ticks,vals,idx,ns,k))
def rolling_oracle(ticks,vals,ns,k,c,closed):
    ans=[]
    for i,t in enumerate(ticks):
        mask=[]
        for j,u in enumerate(ticks):
            d=int(t-u)*k
            if c:
                # indexer bounds symmetric, in traversal direction
                d*=1 if ticks[-1]>ticks[0] else -1
                left=2*d<=ns if closed in ("left","both") else 2*d<ns
                right=2*d>=-ns if closed in ("right","both") else 2*d>-ns
                m=left and right
            else:
                d*=1 if ticks[-1]>ticks[0] else -1
                left=d<=ns if closed in ("left","both") else d<ns
                right=d>=0 if closed in ("right","both") else d>0
                m=j<=i and left and right
            if m: mask.append(vals[j])
        ans.append(sum(mask) if mask else float("nan"))
    return np.array(ans)
def ewm_oracle(ticks,vals,ns,k):
    ans=[]
    for i,t in enumerate(ticks):
        w=[math.exp2(-float(int(t-u)*k)/ns) for u in ticks[:i+1]]
        ans.append(math.fsum(v*z for v,z in zip(vals[:i+1],w))/math.fsum(w))
    return np.array(ans)
stats=collections.Counter()
examples={}
for method,(r,e) in patches.items():
    Rolling._validate=r
    ewm._calculate_deltas=e
    for unit,direction,j,ticks,vals,idx,ns,k in fixtures:
        s=pd.Series(vals,index=idx)
        kind="integer" if ns%k==0 else "fractional"
        for center in (False,True):
            for closed in ("left","right","both","neither"):
                expect=rolling_oracle(ticks,vals,ns,k,center,closed)
                tag=(method,"roll",kind,center,closed)
                stats[tag+("total",)]+=len(vals)
                try:
                    got=s.rolling(pd.Timedelta(ns,unit="ns"),center=center,closed=closed).sum().to_numpy()
                    eq=np.isclose(got,expect,rtol=0,atol=0,equal_nan=True)
                    stats[tag+("match",)]+=int(eq.sum())
                    if not eq.all() and tag not in examples: examples[tag]=[unit,direction,j,ns,ticks.tolist(),vals.tolist(),got.tolist(),expect.tolist()]
                except Exception as ex:
                    stats[tag+("raises",)]+=1
                    if tag not in examples: examples[tag]=[unit,direction,j,ns,str(ex)]
        if direction==1:
            tag=(method,"ewm",kind)
            expect=ewm_oracle(ticks,vals,ns,k)
            stats[tag+("total",)]+=len(vals)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",RuntimeWarning)
                    got=s.ewm(halflife=pd.Timedelta(ns,unit="ns"),times=idx).mean().to_numpy()
                eq=np.isclose(got,expect,rtol=2e-12,atol=2e-12)
                stats[tag+("match",)]+=int(eq.sum())
                if not eq.all() and tag not in examples: examples[tag]=[unit,j,ns,got.tolist(),expect.tolist()]
            except Exception as ex:
                stats[tag+("raises",)]+=1
                if tag not in examples: examples[tag]=[unit,j,ns,str(ex)]
Rolling._validate=r0
ewm._calculate_deltas=e0
print("versions",pd.__version__,np.__version__,"fixtures",len(fixtures))
for method in patches:
    for op in ["roll","ewm"]:
        for kind in ["integer","fractional"]:
            totals={x:sum(v for key,v in stats.items() if key[:3]==(method,op,kind) and key[-1]==x) for x in ["total","match","raises"]}
            print(method,op,kind,totals)
for k,v in examples.items():
    if k[0] in ("pr24","pr31"): print("CANDIDATE",k,v)
# Ensure oracle sanity for baseline integral widths, and candidates.
for method in patches:
    for op in ["roll","ewm"]:
        matching=sum(v for k,v in stats.items() if k[:3]==(method,op,"integer") and k[-1]=="match")
        total=sum(v for k,v in stats.items() if k[:3]==(method,op,"integer") and k[-1]=="total")
        print("integer control",method,op,matching,total)
print("PERIOD INDEX (separate, rolling only)")
period=collections.Counter()
period_ex={}
for method,(r,e) in patches.items():
    Rolling._validate=r
    for unit,direction,j,ticks,vals,idx,ns,k in fixtures:
        pi=pd.PeriodIndex.from_ordinals(ticks,freq=unit)
        s=pd.Series(vals,index=pi)
        kind="integer" if ns%k==0 else "fractional"
        for center in (False,True):
            for closed in ("left","right","both","neither"):
                expect=rolling_oracle(ticks,vals,ns,k,center,closed)
                tag=(method,kind,center,closed)
                period[tag+("total",)]+=len(vals)
                try:
                    got=s.rolling(pd.Timedelta(ns,unit="ns"),center=center,closed=closed).sum().to_numpy()
                    eq=np.isclose(got,expect,rtol=0,atol=0,equal_nan=True)
                    period[tag+("match",)]+=int(eq.sum())
                    if not eq.all() and tag not in period_ex: period_ex[tag]=[unit,direction,j,ns,ticks.tolist(),vals.tolist(),got.tolist(),expect.tolist()]
                except Exception as ex:
                    period[tag+("raises",)]+=1
                    if tag not in period_ex: period_ex[tag]=[unit,direction,j,ns,type(ex).__name__,str(ex)]
Rolling._validate=r0
for method in patches:
    for kind in ["integer","fractional"]:
        totals={x:sum(v for key,v in period.items() if key[:2]==(method,kind) and key[-1]==x) for x in ["total","match","raises"]}
        print(method,kind,totals)
for k,v in period_ex.items():
    if k[0] in ("pr24","pr31"): print("PERIOD CANDIDATE",k,v)
# Dependable accounting: every expected case either agrees, disagrees or raises.
assert len(fixtures)==1224
for method in patches:
    for kind,total in [("integer",34560),("fractional",82944)]:
        assert sum(v for k,v in stats.items() if k[:3]==(method,"roll",kind) and k[-1]=="total")==total
        assert sum(v for k,v in period.items() if k[:2]==(method,kind) and k[-1]=="total")==total
```

Sources: the linked issue and PRs and their pinned revisions; [pandas rolling API](https://pandas.pydata.org/docs/reference/api/pandas.Series.rolling.html), [pandas ewm API](https://pandas.pydata.org/docs/reference/api/pandas.Series.ewm.html). Source code remains under its upstream license; the independent experiment reads those bodies at replay time.
