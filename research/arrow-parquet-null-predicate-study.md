# Parquet predicate filtering with nullable values: a reproducibility study

Independent data-engineering study · 2026-12-30

Environment: Python 3.12.16, PyArrow 25.0.1, SQLite 3.55.0.

## Findings

Twelve predicates were compared against explicit Python SQL three-valued logic. Synthetic fixtures contained 192 rows, independently nullable integer columns, four missing-value probabilities, eight seeds, three row layouts and three Parquet row-group sizes.

All results agreed: 4,992 exact row-ID comparisons (384 SQLite, 1,152 in-memory Arrow, 3,456 Parquet), 958,464 predicate-row observations, and 288 exact Parquet round trips covering 2,016 row groups.

At 80% configured missingness across 1,536 synthetic rows:

| Predicate | Selected | UNKNOWN |
|---|---:|---:|
| a > 2 | 85 | 1203 |
| NOT(a > 2) | 248 | 1203 |
| a > 2 OR a IS NULL | 1288 | 0 |
| (a > 2) AND (b <= -1) | 8 | 1140 |
| NOT(AND) | 388 | 1140 |
| (a > 2) OR (b <= -1) | 213 | 1290 |
| NOT(OR) | 33 | 1290 |
| a = b | 7 | 1461 |
| a != b | 68 | 1461 |

Negating a predicate does not recover all records excluded by the original filter: UNKNOWN remains UNKNOWN under negation. Explicit null handling is necessary if missing records should be included.

## Reproduce

Standalone Python script; data and Parquet buffers in memory.

```python
import random, sqlite3, sys
import pyarrow as pa, pyarrow.dataset as ds, pyarrow.parquet as pq

P = {
 "a_gt_2": (">","a",2),
 "not_a_gt_2": ("not",(">", "a",2)),
 "and": ("and",(">", "a",2),("<=","b",-1)),
 "not_and": ("not",("and",(">", "a",2),("<=","b",-1))),
 "or": ("or",(">", "a",2),("<=","b",-1)),
 "not_or": ("not",("or",(">", "a",2),("<=","b",-1))),
 "a_null": ("null","a"),
 "a_valid": ("not",("null","a")),
 "a_eq_b": ("=","a","b"),
 "a_ne_b": ("!=","a","b"),
 "explicit_null_inclusion": ("or",(">", "a",2),("null","a")),
 "mixed": ("and",("or",(">", "a",2),("null","b")),("not",("null","a"))),
}

def val(x,row): return row[x] if isinstance(x,str) else x

def eval3(p,row):
 op,*x=p
 if op=="null": return row[x[0]] is None
 if op=="not":
  v=eval3(x[0],row)
  return None if v is None else not v
 if op in ("and","or"):
  a,b=(eval3(e,row) for e in x)
  if op=="and":
   return False if a is False or b is False else None if a is None or b is None else True
  return True if a is True or b is True else None if a is None or b is None else False
 a,b=(val(y,row) for y in x)
 if a is None or b is None: return None
 return {">":lambda:a>b,"<=":lambda:a<=b,"=":lambda:a==b,"!=":lambda:a!=b}[op]()

def arrow(p):
 op,*x=p
 if op=="null": return ds.field(x[0]).is_null()
 if op=="not": return ~arrow(x[0])
 if op=="and": return arrow(x[0]) & arrow(x[1])
 if op=="or": return arrow(x[0]) | arrow(x[1])
 a,b=(ds.field(y) if isinstance(y,str) else y for y in x)
 return {">":lambda:a>b,"<=":lambda:a<=b,"=":lambda:a==b,"!=":lambda:a!=b}[op]()

def sql(p):
 op,*x=p
 if op=="null": return f"({x[0]} IS NULL)"
 if op=="not": return f"(NOT {sql(x[0])})"
 if op in ("and","or"): return f"({sql(x[0])} {op.upper()} {sql(x[1])})"
 return f"({x[0]} {op} {x[1]})"

for a,b,expected in [
 (None,-2,(None,None,True,False)),
 (0,None,(False,True,None,None)),
 (3,None,(None,None,True,False))
]:
 row={"a":a,"b":b}
 got=tuple(eval3(P[k],row) for k in ("and","not_and","or","not_or"))
 assert got==expected,(row,got,expected)

schema=pa.schema([("id",pa.int64()),("a",pa.int64()),("b",pa.int64())])
n=192
counts={q:{k:[0,0,0] for k in P} for q in (0,.1,.4,.8)}
checks=roundtrips=groups=0

for q in counts:
 for seed in range(8):
  rng=random.Random(30120+seed)
  base=[(i, None if rng.random()<q else rng.randint(-5,5),
            None if rng.random()<q else rng.randint(-5,5)) for i in range(n)]
  rows=[{"a":a,"b":b} for _,a,b in base]
  con=sqlite3.connect(":memory:")
  con.execute("CREATE TABLE t (id INTEGER, a INTEGER, b INTEGER)")
  con.executemany("INSERT INTO t VALUES (?,?,?)",base)
  expected={}
  for k,p in P.items():
   truth=[eval3(p,row) for row in rows]
   expected[k]=[i for i,v in enumerate(truth) if v is True]
   assert [r[0] for r in con.execute("SELECT id FROM t WHERE "+sql(p)+" ORDER BY id")]==expected[k]
   counts[q][k][0]+=len(expected[k])
   counts[q][k][1]+=sum(v is None for v in truth)
   counts[q][k][2]+=len(truth)
   checks+=1
  con.close()
  for layout in ("random","sorted","null_cluster"):
   if layout=="random": order=base
   elif layout=="sorted": order=sorted(base,key=lambda r:(r[1] is None, r[1] or 0))
   else: order=sorted(base,key=lambda r:(r[1] is None,r[2] is None))
   t=pa.Table.from_pylist([dict(zip(("id","a","b"),r)) for r in order],schema=schema)
   for k,p in P.items():
    got=sorted(ds.dataset(t).to_table(columns=["id"],filter=arrow(p))["id"].to_pylist())
    assert got==expected[k],(q,seed,layout,k,got,expected[k])
    checks+=1
   for size in (12,48,192):
    sink=pa.BufferOutputStream()
    pq.write_table(t,sink,row_group_size=size,write_statistics=True)
    buf=sink.getvalue()
    assert pq.read_table(pa.BufferReader(buf)).equals(t)
    roundtrips+=1
    fragment=ds.ParquetFileFormat().make_fragment(pa.BufferReader(buf))
    groups+=fragment.metadata.num_row_groups
    for k,p in P.items():
     got=sorted(fragment.to_table(schema=schema,columns=["id"],filter=arrow(p))["id"].to_pylist())
     assert got==expected[k],(q,seed,layout,size,k,got,expected[k])
     checks+=1

print(sys.version.split()[0],pa.__version__,sqlite3.sqlite_version)
print("checks",checks,"roundtrips",roundtrips,"row_groups",groups)
for q in counts:
 print("missing_probability",q)
 for k in P:
  print(k,*counts[q][k])
```

Observed output (80% subset):

```text
3.12.16 25.0.1 3.55.0
checks 4992 roundtrips 288 row_groups 2016
missing_probability 0.8
a_gt_2 85 1203 1536
not_a_gt_2 248 1203 1536
and 8 1140 1536
not_and 388 1140 1536
or 213 1290 1536
not_or 33 1290 1536
a_null 1203 0 1536
a_valid 333 0 1536
a_eq_b 7 1461 1536
a_ne_b 68 1461 1536
explicit_null_inclusion 1288 0 1536
mixed 277 0 1536
```

## Scope

Not a newly discovered defect or upstream contribution. Does not measure performance or extent of row-group pruning. Applies to tested versions, nullable int64 values, predicates and layouts, not NaNs, nested columns, arbitrary expressions or other query engines. Repeated predicate-row observations are not statistically independent.
