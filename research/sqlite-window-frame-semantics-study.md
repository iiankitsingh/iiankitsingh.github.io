# SQLite window frames: rows, timestamp groups and numeric ranges

**Scope:** Independent reproducible SQL semantics study, not defect or upstream PR. Python 3.12.16, SQLite 3.55.0.

40 seeded synthetic sales tables (2635 rows) with ties, missing timestamps, irregular gaps, negative amounts, null partition and all-null amount partition. Compare 12 window specs, ASC/DESC and NULLS FIRST/LAST. Each SUM(amount), COUNT(amount), COUNT(*) compared to Python oracle; repeat after insertion order changes. ROWS has deterministic event-id tie-breaker; peer windows use timestamp alone.

320 queries, 758,880 matching aggregate cells, 10,540 replayed rows. Two separate runs byte-identical. Among first-pass output rows:

| Comparison | Different | Percent |
|---|---:|---:|
| ROWS 2 vs GROUPS 1 COUNT(amount) | 6528 | 61.94% |
| Cumulative ROWS vs default RANGE SUM | 4198 | 39.83% |
| GROUPS 1 vs RANGE 2 SUM | 2950 | 27.99% |

These are intentionally different metrics. ROWS counts individual events, GROUPS counts tied timestamp groups, RANGE counts numeric distance. Default ordered aggregate is peer-inclusive cumulative RANGE. For example at timestamp 1 with amounts 10 and 20, first row cumulative ROWS (after preceding NULL amount 5) yields 15, default RANGE yields 35.

Choose window by intended meaning and explicitly handle missing timestamps. COUNT(*) includes all rows; COUNT(amount) ignores missing values; SUM of entirely null or empty frame is NULL. Scope: integral timestamp data, one SQLite version, synthetic tables, no performance benchmark or cross-database claim. Primary reference: [SQLite window functions](https://www.sqlite.org/windowfunctions.html).

## Reproduce

Save as audit.py and run python3 audit.py. Standard library only; in-memory tables.

```python
import sqlite3, random, itertools, hashlib, platform
from collections import defaultdict

SEEDS = range(20261230, 20261270)
DIRECTIONS = ("ASC", "DESC")
NULL_ORDERS = ("FIRST", "LAST")
FRAMES = (
    ("rows_running", "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"),
    ("rows_2", "ROWS BETWEEN 2 PRECEDING AND CURRENT ROW"),
    ("rows_center", "ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING"),
    ("range_default", ""),
    ("groups_1", "GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW"),
    ("groups_center", "GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING"),
    ("range_2", "RANGE BETWEEN 2 PRECEDING AND CURRENT ROW"),
    ("range_center", "RANGE BETWEEN 2 PRECEDING AND 2 FOLLOWING"),
    ("range_peer", "RANGE BETWEEN CURRENT ROW AND CURRENT ROW"),
    ("exclude_current", "GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW"),
    ("exclude_group", "GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE GROUP"),
    ("exclude_ties", "GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE TIES"),
)
def fixture(seed):
    rng=random.Random(seed)
    out=[]
    for store in (None, "A", "B", "C"):
        n=rng.randint(7,25)
        for i in range(n):
            tick=rng.choice([None,None,-2,-2,0,0,1,1,3,6,6,10])
            amount=None if store=="C" or rng.random()<.23 else rng.randint(-30,100)
            out.append((len(out)+1,store,tick,amount))
    return out
def key(rec,direction,nulls):
    tick=rec[2]
    if tick is None:
        return (0 if nulls=="FIRST" else 1,0,rec[0])
    return (1 if nulls=="FIRST" else 0,
            tick if direction=="ASC" else -tick, rec[0])
def oracle(data,direction,nulls):
    partitions=defaultdict(list)
    for rec in data: partitions[rec[1]].append(rec)
    result={}
    for records in partitions.values():
        ordered=sorted(records,key=lambda r:key(r,direction,nulls))
        groups=[list(g) for _,g in itertools.groupby(ordered,key=lambda r:r[2])]
        group_ix={r[0]:i for i,g in enumerate(groups) for r in g}
        for i,rec in enumerate(ordered):
            g=group_ix[rec[0]]
            tick=rec[2]
            nearby=[]
            for other in ordered:
                t=other[2]
                if tick is None or t is None:
                    if tick is None and t is None: nearby.append(other)
                elif abs(t-tick)<=2: nearby.append(other)
            def preceding(t):
                if tick is None: return t is None
                if t is None: return False
                delta=tick-t if direction=="ASC" else t-tick
                return 0<=delta<=2
            gprev=list(itertools.chain.from_iterable(groups[max(g-1,0):g+1]))
            gcenter=list(itertools.chain.from_iterable(groups[max(g-1,0):g+2]))
            windows=(
                ordered[:i+1],ordered[max(i-2,0):i+1],ordered[max(i-1,0):i+2],
                list(itertools.chain.from_iterable(groups[:g+1])),
                gprev,gcenter,[r for r in ordered if preceding(r[2])],
                nearby,groups[g],
                [r for r in gprev if r[0]!=rec[0]],
                [r for r in gprev if r[2]!=tick],
                [r for r in gprev if r[2]!=tick or r[0]==rec[0]]
            )
            cells=[]
            for vals in windows:
                amounts=[r[3] for r in vals if r[3] is not None]
                cells.extend([sum(amounts) if amounts else None,len(amounts),len(vals)])
            result[rec[0]]=tuple(cells)
    return result
def query(conn,direction,nulls):
    columns=[]
    for name,frame in FRAMES:
        order=f"tick {direction} NULLS {nulls}"
        if name.startswith("rows_"): order+=", event_id ASC"
        spec=f"PARTITION BY store ORDER BY {order} {frame}"
        columns.extend(f"{fn} OVER ({spec})" for fn in ("SUM(amount)","COUNT(amount)","COUNT(*)"))
    q="SELECT event_id,"+",".join(columns)+" FROM sales ORDER BY event_id"
    return {r[0]:r[1:] for r in conn.execute(q)}
def run():
    print("Python",platform.python_version(),"SQLite",sqlite3.sqlite_version)
    checks=rows=queries=fixtures=replays=0
    disagreements=defaultdict(int)
    digest=hashlib.sha256()
    for seed in SEEDS:
        data=fixture(seed)
        fixtures+=1
        rows+=len(data)
        c=sqlite3.connect(":memory:")
        c.execute("CREATE TABLE sales(event_id INTEGER UNIQUE,store TEXT,tick INTEGER,amount INTEGER)")
        actuals={}
        for rep in range(2):
            c.execute("DELETE FROM sales")
            shuffled=data.copy()
            random.Random(seed+rep*10000).shuffle(shuffled)
            c.executemany("INSERT INTO sales VALUES (?,?,?,?)",shuffled)
            for direction,nulls in itertools.product(DIRECTIONS,NULL_ORDERS):
                got=query(c,direction,nulls)
                expected=oracle(data,direction,nulls)
                queries+=1
                assert got==expected, (seed,rep,direction,nulls)
                checks+=len(got)*len(FRAMES)*3
                if rep==0:
                    actuals[direction,nulls]=got
                    digest.update(repr(sorted(got.items())).encode())
                    for vals in got.values():
                        disagreements["rows_vs_groups_1"]+=vals[4]!=vals[13]
                        disagreements["rows_vs_default_running"]+=vals[0]!=vals[9]
                        disagreements["groups_1_vs_range_2"]+=vals[12]!=vals[18]
                else:
                    assert got==actuals[direction,nulls]
                    replays+=len(got)
        c.close()
    print("fixtures",fixtures,"source rows",rows,"queries",queries,
          "cell comparisons",checks,"replayed rows",replays,
          "manifest",digest.hexdigest())
    print("rows2_vs_groups1 COUNT(amount)",disagreements["rows_vs_groups_1"])
    print("rows_running_vs_default SUM",disagreements["rows_vs_default_running"])
    print("groups1_vs_range2 SUM",disagreements["groups_1_vs_range_2"])
    c=sqlite3.connect(":memory:")
    c.execute("CREATE TABLE sales(event_id INTEGER UNIQUE,store TEXT,tick INTEGER,amount INTEGER)")
    c.executemany("INSERT INTO sales VALUES (?,?,?,?)",
                  [(1,"A",1,10),(2,"A",1,20),(3,"A",4,40),
                   (4,"A",4,None),(5,"A",8,80),(6,"A",None,5)])
    print("worked example ASC NULLS FIRST: event_id,tick,amount,rows2,groups1,range2,default,rows_running")
    got=query(c,"ASC","FIRST")
    for i, tick, amount in c.execute("SELECT event_id,tick,amount FROM sales ORDER BY tick ASC NULLS FIRST,event_id"):
        v=got[i]
        print(i,tick,amount,v[3],v[12],v[18],v[9],v[0],sep=",")
    assert got==oracle(list(c.execute("SELECT * FROM sales")),"ASC","FIRST")
    print("worked example validated")
if __name__=="__main__":
    run()
```

Executed output identical across both runs:

```text
Python 3.12.16 SQLite 3.55.0
fixtures 40 source rows 2635 queries 320 cell comparisons 758880 replayed rows 10540 manifest 928354a6689b34d2e16de4d37f83443e939fdf1cd749be66cc841785c1d35289
rows2_vs_groups1 COUNT(amount) 6528
rows_running_vs_default SUM 4198
groups1_vs_range2 SUM 2950
worked example ASC NULLS FIRST: event_id,tick,amount,rows2,groups1,range2,default,rows_running
6,None,5,5,5,5,5,5
1,1,10,15,35,30,35,15
2,1,20,35,35,30,35,35
3,4,40,70,70,40,75,75
4,4,None,60,70,40,75,75
5,8,80,120,120,80,155,155
worked example validated
```
