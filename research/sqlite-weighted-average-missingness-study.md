# SQLite weighted averages: NULL handling and missingness bias

Independent reproducible study, 30 December 2026. Python 3.12.16 and SQLite 3.55.0.

## Method

Generate synthetic groups of 8, 32 and 128 observations with positive integer outcomes, nonnegative integer weights, and missing weights. Compare naive `1.0*sum(x*w)/nullif(sum(w),0)` to complete-pair calculation with each sum restricted to observed x and positive w. The same convention is checked with Python Fraction. Include MCAR and high-value-dependent missingness plus four control groups: empty, zero weights, NULL weights and all-NULL outcomes.

480 fixtures, 5,760 groups, 217,920 rows, 57,600 reference comparisons executed successfully.

Each row summarizes 480 stochastic groups; error means signed difference against pre-missingness weighted average, conditional on a valid observed pair.

|Missingness|Nominal rate|Valid groups|Naive/paired ratio|Paired error|Naive error|
|---|---:|---:|---:|---:|---:|
|MCAR|0%|480|1.000000|0.000000|0.000000|
|MCAR|25%|480|0.748232|−0.233511|−13.069772|
|MCAR|50%|474|0.504565|−0.512396|−25.125152|
|MCAR|75%|454|0.268042|−0.036105|−37.287105|
|High-value dependent|0%|480|1.000000|0.000000|0.000000|
|High-value dependent|25%|480|0.743698|−5.339739|−16.931001|
|High-value dependent|50%|473|0.511980|−15.818803|−32.252826|
|High-value dependent|75%|460|0.337030|−27.510071|−42.362454|

The naive calculation includes weights for rows missing outcomes. Whenever both estimates exist, their ratio equals coverage of observed positive weight. 23 stochastic groups had misleading zero naive results despite no positive-weight observed outcome. Correct pairing reduces denominator mismatch, but does not remove selection bias.

## Reproduction

```python
import random
import sqlite3
import sys
import math
from fractions import Fraction
from collections import defaultdict

print(sys.version.split()[0], sqlite3.sqlite_version)
def same(a, b):
    return (a is None if b is None else a is not None and math.isclose(
        a, float(b), rel_tol=1e-12, abs_tol=1e-12))
con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE g(id INTEGER PRIMARY KEY);
CREATE TABLE t(g INTEGER, x INTEGER, w INTEGER);
""")
con.executemany("INSERT INTO g VALUES(?)", [(i,) for i in range(12)])
sql = """
SELECT g.id,
 count(t.g), count(t.x), count(t.w),
 count(CASE WHEN x IS NOT NULL AND w > 0 THEN 1 END),
 sum(w),
 sum(CASE WHEN x IS NOT NULL AND w > 0 THEN w END),
 sum(CASE WHEN x IS NOT NULL AND w > 0 THEN x*w END),
 1.0*sum(x*w)/nullif(sum(w),0),
 1.0*sum(CASE WHEN x IS NOT NULL AND w > 0 THEN x*w END)/
   nullif(sum(CASE WHEN x IS NOT NULL AND w > 0 THEN w END),0),
 avg(x)
FROM g LEFT JOIN t ON g.id=t.g
GROUP BY g.id ORDER BY g.id
"""
rng = random.Random(20261230)
results = defaultdict(lambda: [0,0,0,0,0,0.,0.,0.,0.])
nchecks = nrows = 0
for n in (8, 32, 128):
    for p in (0., .25, .5, .75):
        for regime in ("MCAR", "high-x"):
            for seed in range(20):
                rows = []
                truth = defaultdict(list)
                for g in range(8):
                    for i in range(n):
                        x = rng.randint(1,100)
                        w = rng.choice([0,1,1,2,3,5,10])
                        if rng.random() < .15:
                            w = None
                        truth[g].append((x,w))
                        probability = p if regime == "MCAR" else min(1.,2*p*x/100)
                        if rng.random() < probability:
                            x = None
                        rows.append((g,x,w))
                rows += [(9,2,0), (9,4,0), (10,3,None), (10,None,None),
                         (11,None,2), (11,None,3)]
                con.execute("DELETE FROM t")
                con.executemany("INSERT INTO t VALUES(?,?,?)", rows)
                nrows += len(rows)
                for (g,nr,nx,nw,npos,ws,validw,num,
                     naive,correct,avg) in con.execute(sql):
                    rs = [(x,w) for h,x,w in rows if h == g]
                    xs = [x for x,w in rs if x is not None]
                    ws_all = [w for x,w in rs if w is not None]
                    valid = [(x,w) for x,w in rs
                             if x is not None and w is not None and w > 0]
                    s = sum(w for x,w in valid)
                    a = sum(x*w for x,w in valid)
                    want = Fraction(a,s) if s else None
                    pn = [x*w for x,w in rs if x is not None and w is not None]
                    want_naive = Fraction(sum(pn),sum(ws_all)) if pn and sum(ws_all) else None
                    exp = (len(rs),len(xs),len(ws_all),len(valid),
                           sum(ws_all) if ws_all else None,
                           s if valid else None,a if valid else None)
                    assert (nr,nx,nw,npos,ws,validw,num) == exp
                    assert same(naive,want_naive)
                    assert same(correct,want)
                    assert same(avg,Fraction(sum(xs),len(xs)) if xs else None)
                    nchecks += 10
                    if g >= 8:
                        continue
                    r = results[regime,p]
                    r[0] += 1
                    if correct is not None:
                        r[1] += 1
                    if naive is not None and correct is None:
                        r[2] += 1
                    if correct is not None and naive is not None:
                        r[3] += 1
                        if not same(naive,want):
                            r[4] += 1
                        r[5] += naive/correct
                        r[6] += s/sum(ws_all)
                        true = Fraction(sum(x*w for x,w in truth[g] if w),sum(ws_all))
                        r[7] += float(want-true)
                        r[8] += float(want_naive-true)
print("fixtures",3*4*2*20,"groups",3*4*2*20*12,
      "rows",nrows,"exact checks",nchecks)
for k,v in sorted(results.items()):
    print(k,v[:5], *(round(v[j]/v[3],6) for j in range(5,9)))
```

Expected summary: 480 fixtures, 5760 groups, 217920 rows, 57600 checks.

## Limitations

Report coverage, counts, and NULL averages instead of substituting zero for missing estimates. Positive integer outcomes, nonnegative weights and modest magnitudes only; negative weights, overflow, imputation, and other engines were not studied. High-value-dependent rates are nominal parameters. No SQLite defect, upstream submission or merge is claimed.
