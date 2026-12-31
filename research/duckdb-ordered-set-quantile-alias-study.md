# DuckDB ordered-set quantiles: alias, direction and list/array parity

**Independent SQL validation study, 31 December 2026.** Not a submitted PR, merged fix, upstream endorsement or security test.

[Issue #31024](https://github.com/duckdb/duckdb/issues/31024) and [existing PR #31032](https://github.com/duckdb/duckdb/pull/31032) are credited to Roland Bouman (@rpbouman). The proposal is still open; this study checks the behavior of the released engine, **not** a build of the proposal.

## Question

A function catalog alias suggests semantic parity, but whether an aggregate recognizes the ordered-set form, input direction and fixed-size fraction vectors is a separate matter. Can ordinary SQL queries silently select a different percentile when only the spelling of the aggregate changes?

## Method

Python 3.12.16 and actual DuckDB 2.0.1, local in-memory database; no external data or services. 216 synthetic groups (2,430 rows, 1,314 nonnull), sizes 1, 2, 3, 4, 7, 10, 31, 32; signed, tied and skewed integer samples; no missing values, deterministic mixed missingness or all-null groups; three repetitions. Each dataset is represented as BIGINT, exact fixed-decimal multiples of 0.125 and calendar dates. Discrete quantile tests cover all three types; continuous quantile tests use BIGINT only.

Compare thirteen fractions, including endpoints, dyadic fractions and decimal tenths, in ascending and descending order. Test canonical names with implicit ordered values, explicit value arguments and standard percentile syntax; the reported alias; scalar fractions, list fractions, fixed-size arrays and explicit array-to-list conversion. The independent Python reference removes SQL NULLs, sorts in requested direction and uses exact rational arithmetic for the Type 1 discrete rank and Type 7 interpolation positions. Null-only groups expect NULL. Continuous comparisons use 1e-12 absolute and relative tolerance. The expected-result count includes all thirteen entries even when a vector query is rejected before execution.

## Results

**543 grouped SQL queries, 210,600 expected scalar results per complete run**, two byte-identical runs. 451 queries executed and 92 were rejected by the binder/unsupported-type checks.

| Outcome | Count |
|---|---:|
| Exact or within-tolerance matches | 146,022 |
| Returned but disagreed with independent oracle | 8,418 |
| Expected result unavailable because query was rejected | 56,160 |
| Total | 210,600 |

| Discrete quantile syntax across three data types | Expected | Matches | Wrong | Unavailable |
|---|---:|---:|---:|---:|
| Canonical ordered scalar, ASC/DESC | 16,848 | 16,848 | 0 | 0 |
| Standard percentile_disc ordered scalar, ASC/DESC | 16,848 | 16,848 | 0 | 0 |
| Alias ordered scalar, ASC/DESC | 16,848 | 0 | 0 | 16,848 |
| Alias explicit scalar, ASC | 8,424 | 8,424 | 0 | 0 |
| Alias explicit scalar, DESC | 8,424 | 4,215 | 4,209 | 0 |
| Alias explicit list, DESC | 8,424 | 4,215 | 4,209 | 0 |

Both scalar and list explicit alias forms silently ignored descending order; 8,418 of 16,848 returned results disagreed. The results include coincidences such as all-null, singleton and tied groups, so agreement on some rows does not establish equivalent direction behavior. For example, with the data [-22, -42], ascending and descending 0th percentiles differ; the explicit alias under descending order returned the lower value while the canonical function returned the upper value.

Fixed arrays were rejected for all tested canonical discrete and continuous combinations (22,464 expected vector entries). Explicit conversion to a variable-length list recovered **22,464/22,464** expected entries across the same eight type/direction combinations. All tested canonical scalar, list, standard ordered-set and converted-array variants matched; the direct ascending alias was also correct.

## Interpretation

Results confirm both error and silent-result aspects described by the existing issue/PR at the release level. In particular, catalog alias metadata alone does not prove the same SQL binding semantics. For released 2.0.1 applications requiring an ordered quantile, prefer the documented canonical function or SQL standard percentile spelling; use documented list-valued fractions when needed. The existing proposed implementation was not compiled or reviewed here, so the data cannot establish that it fixes these cases.

Scope: small synthetic data, grouped aggregates, three discrete input types, one continuous type, positive fractions in [0,1], no window aggregates, no execution-time claims or other engines/versions. Scalar and vector outputs are intentionally counted separately as independent API paths, not independent observations.

## Replay

```sh
python -m venv .venv
.venv/bin/pip install duckdb==2.0.1
# Save the block below as study.py.
.venv/bin/python study.py > run1.txt
.venv/bin/python study.py > run2.txt
diff -u run1.txt run2.txt
```

The output columns are query count, rejected query count, expected, matching, wrong, unavailable.

```python
import collections
import datetime
import decimal
import fractions
import math
import random
import duckdb
F=fractions.Fraction
D=decimal.Decimal
rng=random.Random(31024)
c=duckdb.connect(":memory:")
c.execute("CREATE TABLE sample(g INTEGER,x BIGINT)")
groups={}
rows=[]
for n in (1,2,3,4,7,10,31,32):
    for dist in ("signed","ties","skew"):
        for missing in ("none","some","all"):
            for rep in range(3):
                g=len(groups)
                vals=[]
                for i in range(n):
                    v=rng.randrange(-50,51) if dist=="signed" else (rng.randrange(-2,3) if dist=="ties" else (rng.randrange(90,101) if i%5==0 else rng.randrange(-4,1)))
                    vals.append(None if missing=="all" or (missing=="some" and i%3==0) else v)
                groups[g]=vals
                rows.extend((g,v) for v in vals)
c.executemany("INSERT INTO sample VALUES (?,?)",rows)
c.execute("CREATE VIEW d AS SELECT g,x,CAST(x * 0.125 AS DECIMAL(12,3)) AS decval, DATE '2024-01-01' + CAST(x AS INTEGER) AS dayval FROM sample")
fractions_text=["0","0.125","0.25","0.375","0.5","0.625","0.75","0.875","1","0.1","0.2","0.3","0.9"]
ps=list(map(F,fractions_text))
p_list="["+",".join(fractions_text)+"]"
array=f"{p_list}::DOUBLE[{len(ps)}]"
stats=collections.Counter()
examples={}
def convert(x,kind):
    if kind=="integer":return x
    if kind=="decimal":return D(x)*D("0.125")
    if kind=="date":return datetime.date(2024,1,1)+datetime.timedelta(days=x)
def oracle(g,kind,op,p,desc):
    vals=sorted([x for x in groups[g] if x is not None],reverse=desc)
    if not vals:return None
    if op=="disc":
        idx=max(0,math.ceil(p*len(vals))-1)
        return convert(vals[idx],kind)
    h=p*(len(vals)-1)
    i=h.numerator//h.denominator
    f=h-i
    return float(vals[i]*(1-f)+vals[min(i+1,len(vals)-1)]*f)
def cmp(got,expect,op):
    if expect is None:return got is None
    if got is None:return False
    if op=="cont":return math.isclose(got,expect,rel_tol=1e-12,abs_tol=1e-12)
    return got==expect
def test(tag,sql,kind,op,pars,desc,vector):
    key=(kind,op,tag,"DESC" if desc else "ASC")
    stats[key+("queries",)]+=1
    stats[key+("expected",)]+=len(groups)*len(pars)
    try:
        out=c.execute("SELECT g,"+sql+" FROM d GROUP BY g ORDER BY g").fetchall()
    except (duckdb.BinderException,duckdb.NotImplementedException) as exc:
        stats[key+("rejected",)]+=1
        stats[key+("unavailable",)]+=len(groups)*len(pars)
        examples.setdefault(key,[type(exc).__name__,str(exc).splitlines()[0]])
        return
    assert len(out)==len(groups)
    for g,got in out:
        assert g in groups
        if vector:
            if got is None: got=[None]*len(pars)
            else:assert len(got)==len(pars)
        else:got=[got]
        for observed,p in zip(got,pars):
            expected=oracle(g,kind,op,p,desc)
            match=cmp(observed,expected,op)
            stats[key+("match" if match else "wrong",)]+=1
            if not match:examples.setdefault(key,[g,str(p),str(observed),str(expected),groups[g]])
for kind,col in [("integer","x"),("decimal","decval"),("date","dayval")]:
    for desc in (False,True):
        direction="DESC" if desc else "ASC"
        order=f"ORDER BY {col} {direction}"
        for q,p in zip(fractions_text,ps):
            for tag,expr in [
                ("canonical_ordered",f"quantile_disc({q} {order})"),
                ("canonical_explicit",f"quantile_disc({col},{q} {order})"),
                ("standard",f"percentile_disc({q}) WITHIN GROUP ({order})"),
                ("alias_ordered",f"quantile({q} {order})"),
                ("alias_explicit",f"quantile({col},{q} {order})")]:
                test(tag,expr,kind,"disc",[p],desc,False)
            if not desc:
                test("alias_direct",f"quantile({col},{q})",kind,"disc",[p],False,False)
        for tag,expr in [
            ("canonical_list",f"quantile_disc({p_list} {order})"),
            ("canonical_array",f"quantile_disc({array} {order})"),
            ("array_to_list",f"quantile_disc(CAST({array} AS DOUBLE[]) {order})"),
            ("alias_list",f"quantile({p_list} {order})"),
            ("alias_explicit_list",f"quantile({col},{p_list} {order})")]:
            test(tag,expr,kind,"disc",ps,desc,True)
# Continuous quantiles only on integer inputs (avoid decimal-return rounding).
for desc in (False,True):
    direction="DESC" if desc else "ASC"
    order=f"ORDER BY x {direction}"
    for q,p in zip(fractions_text,ps):
        for tag,expr in [
            ("canonical_ordered",f"quantile_cont({q} {order})"),
            ("canonical_explicit",f"quantile_cont(x,{q} {order})"),
            ("standard",f"percentile_cont({q}) WITHIN GROUP ({order})")]:
            test(tag,expr,"integer","cont",[p],desc,False)
    for tag,expr in [
        ("canonical_list",f"quantile_cont({p_list} {order})"),
        ("canonical_array",f"quantile_cont({array} {order})"),
        ("array_to_list",f"quantile_cont(CAST({array} AS DOUBLE[]) {order})")]:
        test(tag,expr,"integer","cont",ps,desc,True)
print("version",duckdb.__version__,"groups",len(groups),"rows",len(rows),"nonnull",sum(v is not None for _,v in rows))
print("alias catalog",c.sql("SELECT DISTINCT function_name,alias_of FROM duckdb_functions() WHERE function_name IN ('quantile','quantile_disc') ORDER BY ALL").fetchall())
for key in sorted({key[:-1] for key in stats}):
    vals=[stats[key+(v,)] for v in ("queries","rejected","expected","match","wrong","unavailable")]
    print(*key,*vals)
    assert vals[2]==sum(vals[3:])
    if key in examples:print(" example",examples[key])
print("TOTAL",*[sum(v for k,v in stats.items() if k[-1]==z) for z in ("queries","rejected","expected","match","wrong","unavailable")])
```

Sources: linked issue and existing PR; [DuckDB 2.0 aggregate functions documentation](https://duckdb.org/docs/2.0/sql/functions/aggregates).
