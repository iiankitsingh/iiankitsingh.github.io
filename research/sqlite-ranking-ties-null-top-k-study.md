# SQLite ranking and top-k selection with tied and nullable keys

Independent data-engineering reproducibility study · 2026-12-30

## Findings

ROW_NUMBER, RANK and DENSE_RANK answer different questions when scores are tied. A top-three query using RANK can return more than three records per partition.

SQLite 3.55.0: 216 synthetic datasets, 13,536 input rows, 864 queries, 54,144 result rows. All 324,864 oracle field comparisons and 23,328 top-k controls passed; two executions identical.

Selected results across 144 nonsingleton partition/order combinations per row:

| Possible scores | Missing probability | ROW_NUMBER ≤3 | RANK ≤3 | DENSE_RANK ≤3 |
|---:|---:|---:|---:|---:|
|2|0|432|2302|4440|
|7|0|432|854|2000|
|100|0|432|452|514|
|100|.5|432|1388|1530|
|100|1|432|4440|4440|

ROW_NUMBER enforces a fixed count where enough observations exist, with stable tie-breaker. RANK retains boundary ties; DENSE_RANK selects score groups. NULL values form peers without an additional distinguishing key.

## Reproduce

Python 3.12.16 and SQLite 3.55.0.

```python
import itertools, random, sqlite3, sys, math
from collections import Counter, defaultdict
from fractions import Fraction

RANK_SQL = """
SELECT p,id,score,
       row_number() OVER (PARTITION BY p ORDER BY {order}, id),
       rank()       OVER (PARTITION BY p ORDER BY {order}),
       dense_rank() OVER (PARTITION BY p ORDER BY {order}),
       percent_rank() OVER (PARTITION BY p ORDER BY {order}),
       cume_dist()    OVER (PARTITION BY p ORDER BY {order})
FROM data ORDER BY p,id
"""
con=sqlite3.connect(":memory:")
con.execute("CREATE TABLE data (p INTEGER NOT NULL,id INTEGER PRIMARY KEY,score INTEGER)")
rng=random.Random(20261230)
counts=Counter()
top=defaultdict(Counter)

def compare(rows, desc, nulls_first):
    bypart=defaultdict(list)
    for p,i,s in rows: bypart[p].append((i,s))
    order=("score DESC" if desc else "score ASC")+(" NULLS FIRST" if nulls_first else " NULLS LAST")
    con.execute("DELETE FROM data")
    con.executemany("INSERT INTO data VALUES(?,?,?)",rows)
    actual=con.execute(RANK_SQL.format(order=order)).fetchall()
    expected={}
    for p,group in bypart.items():
        n=len(group)
        def sort_key(pair):
            i,s=pair
            bucket=(0 if nulls_first else 1) if s is None else (1 if nulls_first else 0)
            return bucket,0 if s is None else (-s if desc else s),i
        ordered=sorted(group,key=sort_key)
        dense=0
        for s,peer_iter in itertools.groupby(ordered, key=lambda pair:pair[1]):
            peers=list(peer_iter)
            dense+=1
            rank=ordered.index(peers[0])+1
            end=rank+len(peers)-1
            for j,(i,_) in enumerate(peers):
                expected[p,i]=(s,rank+j,rank,dense,
                    Fraction(rank-1,n-1) if n>1 else Fraction(0),
                    Fraction(end,n))
    assert len(actual)==len(expected)
    counts["queries"]+=1
    result=defaultdict(list)
    for p,i,s,rn,r,dr,pr,cd in actual:
        e=expected[p,i]
        assert (s,rn,r,dr)==e[:4]
        assert math.isclose(pr,float(e[4]),rel_tol=0,abs_tol=1e-15)
        assert math.isclose(cd,float(e[5]),rel_tol=0,abs_tol=1e-15)
        counts["row_checks"]+=1
        counts["field_checks"]+=6
        result[p].append((rn,r,dr,s))
    return result

for n,levels,q,rep in itertools.product((4,20,64),(2,7,100),(0,.1,.5,1),range(6)):
    rows=[]
    for p,size in enumerate((1,n,n+3)):
        for j in range(size):
            s=None if rng.random()<q else rng.randrange(levels)
            rows.append((p,len(rows),s))
    rng.shuffle(rows)
    counts["fixtures"]+=1
    counts["input_rows"]+=len(rows)
    for desc,nf in itertools.product((False,True),repeat=2):
        actual=compare(rows,desc,nf)
        for p,g in actual.items():
            for k in (1,3,5):
                rn=sum(a<=k for a,_,_,_ in g)
                rank=sum(b<=k for _,b,_,_ in g)
                dense=sum(c<=k for _,_,c,_ in g)
                assert rn==min(k,len(g))
                assert rn<=rank<=dense<=len(g)
                counts["top_k_checks"]+=3
                if k==3 and p!=0:
                    t=top[levels,q]
                    t["partitions"]+=1
                    t["rn_rows"]+=rn
                    t["rank_rows"]+=rank
                    t["dense_rows"]+=dense
                    t["rank_expansions"]+=rank>rn
                    t["dense_expansions"]+=dense>rn
print(sys.version.split()[0],sqlite3.sqlite_version)
print(dict(sorted(counts.items())))
print("levels null_prob partitions rn_rows rank_rows dense_rows rank_expansions dense_expansions")
for (levels,q),t in sorted(top.items()):
    print(levels,q,*(t[k] for k in ("partitions","rn_rows","rank_rows","dense_rows","rank_expansions","dense_expansions")))
```

Verified output:

```text
3.12.16 3.55.0
{'field_checks': 324864, 'fixtures': 216, 'input_rows': 13536, 'queries': 864, 'row_checks': 54144, 'top_k_checks': 23328}
levels null_prob partitions rn_rows rank_rows dense_rows rank_expansions dense_expansions
2 0 144 432 2302 4440 134 144
2 0.1 144 432 1501 4440 125 144
2 0.5 144 432 1781 4440 126 144
2 1 144 432 4440 4440 144 144
7 0 144 432 854 2000 100 132
7 0.1 144 432 718 1753 97 140
7 0.5 144 432 1445 2079 104 132
7 1 144 432 4440 4440 144 144
100 0 144 432 452 514 16 50
100 0.1 144 432 550 666 44 62
100 0.5 144 432 1388 1530 76 92
100 1 144 432 4440 4440 144 144
```

## Interpretation and limitations

Exactly three records: stable unique identifier in ROW_NUMBER ordering. Inclusive positional boundary ties: omit identifier from RANK ordering. Three distinct levels: DENSE_RANK. If NULL means unavailable, consider explicitly excluding it before ranking; NULLS LAST does not remove them from percentile denominators.

Documented semantics, not a defect report. One version, integer keys, synthetic scores, explicit NULL positions; not performance or other engines/collations/mixed data. Repeated orderings are not independent. No upstream contribution or peer-reviewed publication claimed.
