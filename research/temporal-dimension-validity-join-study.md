# Temporal dimension joins: expired records and overlapping validity intervals

**Independent SQL conformance experiment, December 31, 2026.** This study tests query semantics in SQLite, not the implementations of DuckDB or PostgreSQL. All data are synthetic.

## Question

A dimension history has an inclusive start and exclusive end, i.e. [start, end), and a missing end represents an unbounded interval. Does selecting the latest preceding row, then checking its end, correctly produce the valid record at the probe time? It does for non-overlapping histories in this experiment, but can return a false null when a newer nested record expires and an older record remains active.

The contract is deliberately explicit: preserve every probe, filter on both interval bounds first, and where intervals overlap, resolve using latest start and highest record ID as deterministic tie-breakers. This is an example business rule, not necessarily the appropriate rule for all applications. An all-matches output is separately tested to preserve overlap visibility.

## Design

Python 3.12.16, SQLite 3.55.0 (in-memory database), fixed seed 410239, 192 fixtures, six entities each, 125568 probes, including repeated times, gaps, adjacent endpoints, overlapping histories, equal starts, empty intervals, and unbounded ends. Rows were shuffled before insertion. Four patterns were tested: adjacent contiguous, separated gaps, nested overrides, and mixed overlaps. The SQL variants are: a half-open all-matches range join; an inclusive-end range join; latest preceding record (a correlated SQL subquery modeling one ASOF rule); latest preceding then expiry check; and a half-open range join followed by explicit ROW_NUMBER ranking.

An independent oracle enumerates each covered integer instant for each version, then finds all active IDs and the deterministic winner for each probe. This does not depend on SQL's comparison or window implementation. Results matched byte-for-byte in two executions, with 628800 assertions per execution.

## Results

| Scenario | Probes | Multiple valid records | Latest-only expired matches | Latest then expiry false nulls | Inclusive extra matches | Active-then-rank mismatches |
|---|---:|---:|---:|---:|---:|---:|
| contiguous | 31392 | 0 | 6872 | 0 | 2581 | 0 |
| gaps | 31392 | 0 | 9881 | 0 | 2562 | 0 |
| mixed | 31392 | 15140 | 11313 | 6836 | 5179 | 0 |
| nested | 31392 | 10608 | 18476 | 8112 | 2638 | 0 |

Across all fixtures, 46542 latest-only results returned a row that was no longer valid. A final expiry filter fixed gaps and simple contiguous histories, but missed 14948 valid fallback records in nested/mixed histories. The active-first range join followed by deterministic ranking matched the oracle on every probe, as did the half-open all-matches range query. Including the end created extra matches and could activate empty intervals at a single boundary.

Example: A is valid [0,65), B is valid [5,15); probe time 15. B is the latest preceding record but expired. Applying the end filter after the latest lookup returns NULL rather than A. Filtering for active rows before ranking correctly returns A.

## Interpretation and limits

- If business rules disallow overlapping intervals, enforce that invariant rather than silently hiding duplicates.
- If overlap is valid, filter all potentially active records before choosing the preferred one; document the tie-break.
- Use a half-open interval convention consistently. A NULL end here means unbounded only because the query explicitly defines it so.
- Count ambiguous matches independently and preserve unique probe IDs, including duplicated timestamps.
- This is a semantics test, not a performance comparison. Times are finite integral points, not physical-clock timestamps or bitemporal transaction-time history. Different SCD designs, time zones, or null meanings require separate validation.

Source context: [DuckDB ASOF join documentation](https://duckdb.org/docs/stable/guides/sql_features/asof_join) explains nearest-preceding one-match lookups; [PostgreSQL range documentation](https://www.postgresql.org/docs/current/rangetypes.html) describes range endpoints and exclusion constraints. Neither engine was executed. No upstream defect is claimed.

## Reproduce

Save the following script as temporal-validity-study.py and execute twice using Python 3.12 with its standard library. The printed JSON can be compared byte-for-byte; no packages or external data are required.

```python
import sqlite3, random, json, sys
from collections import defaultdict

def experiment():
    rng = random.Random(410239)
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE dim (id INTEGER PRIMARY KEY, entity INTEGER, lo INTEGER, hi INTEGER);
        CREATE TABLE probe (id INTEGER PRIMARY KEY, entity INTEGER, t INTEGER);
        CREATE INDEX dim_entity_lo ON dim(entity, lo);
    """)
    stats = defaultdict(lambda: defaultdict(int))
    queries = {
       "range": """SELECT p.id, d.id FROM probe p LEFT JOIN dim d
          ON p.entity=d.entity AND d.lo<=p.t AND (d.hi IS NULL OR p.t<d.hi)
          ORDER BY p.id,d.id""",
       "inclusive": """SELECT p.id, d.id FROM probe p LEFT JOIN dim d
          ON p.entity=d.entity AND d.lo<=p.t AND (d.hi IS NULL OR p.t<=d.hi)
          ORDER BY p.id,d.id""",
       "asof": """SELECT p.id, (SELECT d.id FROM dim d WHERE d.entity=p.entity
          AND d.lo<=p.t ORDER BY d.lo DESC,d.id DESC LIMIT 1)
          FROM probe p ORDER BY p.id""",
       "asof_then_expiry": """WITH latest AS (
          SELECT p.id,p.t,(SELECT d.id FROM dim d WHERE d.entity=p.entity AND d.lo<=p.t
          ORDER BY d.lo DESC,d.id DESC LIMIT 1) AS did FROM probe p)
          SELECT l.id,CASE WHEN d.hi IS NULL OR l.t<d.hi THEN l.did ELSE NULL END
          FROM latest l LEFT JOIN dim d ON l.did=d.id ORDER BY l.id""",
       "active_then_rank": """WITH candidates AS (
          SELECT p.id pid,d.id did,ROW_NUMBER() OVER
          (PARTITION BY p.id ORDER BY d.lo DESC,d.id DESC) rn
          FROM probe p LEFT JOIN dim d ON p.entity=d.entity
          AND d.lo<=p.t AND (d.hi IS NULL OR p.t<d.hi))
          SELECT pid,did FROM candidates WHERE rn=1 ORDER BY pid"""
    }
    assertions=0
    def check(p):
        nonlocal assertions
        assertions+=1
        assert p
    for mode in ("contiguous","gaps","nested","mixed"):
      for rep in range(48):
        dims=[]; probes=[]
        for entity in range(6):
          rows=[]
          if mode in ("contiguous","gaps"):
            start=rng.randrange(0,4)
            for j in range(9):
              end=start+rng.randrange(3,10)
              rows.append((start,None if j==8 and rep%2==0 else end))
              start=end+(rng.randrange(1,5) if mode=="gaps" else 0)
          elif mode=="nested":
            rows=[(0,65),(5,15),(13,22),(24,30),(25,28),(35,40),(39,42),(50,53),(60,62)]
            shift=rng.randrange(0,5)
            rows=[(lo+shift,hi+shift) for lo,hi in rows]
          else:
            for j in range(12):
              lo=rng.randrange(0,75)
              if j==11 and rep%2==0: hi=None
              else: hi=lo+rng.randrange(0,24)
              rows.append((lo,hi))
            rows.extend([(20,25),(20,25),(25,25)])
          for lo,hi in rows: dims.append((len(dims)+1,entity,lo,hi))
          for t in range(-2,103): probes.append((len(probes)+1,entity,t))
          for t in (0,20,25,50): probes.append((len(probes)+1,entity,t))
        conn.execute("DELETE FROM dim"); conn.execute("DELETE FROM probe")
        # Deliberately shuffle insertion order, because selection uses an explicit tie-break.
        dd=dims.copy(); rng.shuffle(dd); pp=probes.copy(); rng.shuffle(pp)
        conn.executemany("INSERT INTO dim VALUES (?,?,?,?)",dd)
        conn.executemany("INSERT INTO probe VALUES (?,?,?)",pp)
        results={}
        for m,q in queries.items():
          d=defaultdict(list)
          for pid,did in conn.execute(q): d[pid].append(did)
          results[m]=d
        # Independently enumerate covered integer instants, not SQL predicates.
        coverage=defaultdict(list)
        by_id={i:(lo,hi) for i,_,lo,hi in dims}
        for i,e,lo,hi in dims:
          for t in range(lo,103 if hi is None else min(hi,103)):
            coverage[e,t].append(i)
        s=stats[mode]
        for pid,e,t in probes:
          active=sorted(coverage[e,t])
          oracle_all=active or [None]
          best=max(active,key=lambda x:(by_id[x][0],x)) if active else None
          s["probes"]+=1; s["no_active"]+=not active; s["ambiguous"]+=len(active)>1
          check(results["range"][pid]==oracle_all)
          check(results["active_then_rank"][pid]==[best])
          inc=results["inclusive"][pid]
          s["inclusive_extra_rows"]+=len(set(inc)-set(oracle_all)-{None})
          s["inclusive_mismatch"]+=inc!=oracle_all
          # All actual active values must survive the inclusive variant.
          check(set(active).issubset(set(inc)))
          for m in ("asof","asof_then_expiry","active_then_rank"):
            got=results[m][pid][0]
            s[m+"_mismatch"]+=got!=best
            s[m+"_false_match"]+=got is not None and got not in active
            s[m+"_false_null"]+=got is None and best is not None
            if m=="asof_then_expiry": check(got is None or got in active)
          check(len(results["asof"][pid])==len(results["asof_then_expiry"][pid])==1)
        for m in queries: check(len(results[m])==len(probes))
    return {"python":sys.version.split()[0],"sqlite":sqlite3.sqlite_version,
       "fixtures":192,"assertions":assertions,
       "stats":{k:dict(v) for k,v in stats.items()}}
if __name__=="__main__":
    print(json.dumps(experiment(),sort_keys=True,indent=2))

```
