# Distributed bottom-k sampling with skewed partitions and replayed records

Independent data-engineering reproducibility study, December 2026. No benchmark of a real distributed engine, upstream defect, or production data is claimed.

## Design

Create 12,000 synthetic immutable record IDs and numeric values. Four nonuniform shards contain 100, 400, 1,500 and 10,000 records with base values 100, 50, 20 and 10 respectively, plus ID modulo 7. Compare a fixed partitioning, balanced partitioning by ID modulo 4, and an overlapping/replayed layout (replicating some IDs across and within shards). The estimand counts each distinct record ID once.

For each of 128 seeds, generate a deterministic 64-bit BLAKE2b priority from the seed and ID. Sort by (priority, ID), which supplies a deterministic total order even if priorities tie. Compare global bottom-k with the merge of per-shard bottom-k **distinct IDs**, for k=20,80,200. Also compare an alternative pairwise merge tree and SQLite's independent window-ranking implementation. Under the identical total order, any global bottom-k ID must be among the first k distinct IDs in each shard containing it: otherwise at least k globally distinct IDs precede it. Therefore keeping a local bottom-k, merging distinct IDs and truncating to k is exact, even for partially overlapping shards. This is a set operation under immutable IDs, not an assertion about conflicting versions.

The deliberately incorrect control concatenates retained local IDs without deduplication and takes the first k. On disjoint skewed shards, compare equally sized local quotas (20 per shard, total 80) with a population-size-weighted mean of each shard's sample.

## Results

Population mean = 16.3329167.

| Global sample k | Mean estimate | RMSE | Mean duplicated slots without dedup | Maximum duplicated slots | Seeds affected (out of 128) |
|---:|---:|---:|---:|---:|---:|
| 20 | 16.14883 | 2.58825 | 0.39844 | 3 | 18 |
| 80 | 16.19463 | 1.34225 | 1.89063 | 9 | 59 |
| 200 | 16.20004 | 0.72947 | 4.52344 | 15 | 105 |

The unweighted equal-local quota estimate averaged 48.00674 (RMSE 31.67477), heavily over-representing small high-value shards. The population-weighted local means averaged 16.38606 (RMSE 0.41620). Weighted stratification can outperform global sampling at the same sample size in this particular deliberately homogeneous-within-shard population, provided correct disjoint shard sizes are known. This does not generalize to overlapping or unknown strata, or all distributions.

All distinct-ID bottom-k merges exactly matched the global reference, including replayed shards and alternative merge order. At k=200, the non-deduplicating control lost as many as 15 distinct sample positions (7.5%) and was affected for 105/128 seeds.

## Validation and limitations

Python 3.12.16, NumPy 2.3.5, SQLite 3.55.0. Two executions produced identical output. Each evaluated 128 seeds × 3 layouts × 3 sample sizes and both merge trees (2,304 comparisons of complete ID lists), and 72 SQLite comparisons; 237,600 ordered ID comparisons in total. All samples are deterministic given the seed and input IDs; interpretation as approximate uniform sampling over seeds relies on the distribution of priority values, and this study is not a formal cryptographic or statistical randomness certification. It does not address entity identity resolution, mutable records, arbitrary weighted sampling, or performance on a production warehouse. Background: [Apache DataSketches reservoir sampling and union](https://datasketches.apache.org/docs/Sampling/ReservoirSamplingSketches.html), [DuckDB sampling methods](https://duckdb.org/docs/1.5/sql/query_syntax/samples).

## Reproduce

Save as `study.py` and run twice with the specified versions. No external data required.

```python
import hashlib, sqlite3, sys, numpy as np
N=12000
groups=[np.arange(0,100),np.arange(100,500),np.arange(500,2000),np.arange(2000,N)]
values=np.r_[100+groups[0]%7,50+groups[1]%7,20+groups[2]%7,10+groups[3]%7].astype(float)
layouts={
    'skewed':groups,
    'balanced':[np.arange(i,N,4) for i in range(4)],
    'overlap':[np.r_[g,groups[0],g[:200]] for g in groups]
}
checks=0
stats={k:[] for k in (20,80,200)}
dup_stats={k:[] for k in stats}
means=[]
con=sqlite3.connect(':memory:')
con.execute('CREATE TABLE records(shard INT, id INT, priority BLOB)')
sql="""WITH local_unique AS (
    SELECT DISTINCT shard,id,priority FROM records
), ranked AS (
    SELECT id,priority,ROW_NUMBER() OVER(PARTITION BY shard ORDER BY priority,id) AS rn
    FROM local_unique
), merged AS (
    SELECT DISTINCT id,priority FROM ranked WHERE rn<=?
)
SELECT id FROM merged ORDER BY priority,id LIMIT ?"""
for seed in range(128):
    keys=[hashlib.blake2b(seed.to_bytes(8,'big')+i.to_bytes(8,'big'),digest_size=8).digest() for i in range(N)]
    key=lambda i:(keys[i],i)
    order=sorted(range(N),key=key)
    for k in stats:
        exact=order[:k]
        stats[k].append(values[exact].mean())
        for name,shards in layouts.items():
            local=[sorted(set(map(int,s)),key=key)[:k] for s in shards]
            merged=sorted(set().union(*local),key=key)[:k]
            assert merged==exact
            checks+=k
            # Alternative merge tree; each intermediate merge is capped at k.
            part1=sorted(set(local[0]+local[1]),key=key)[:k]
            part2=sorted(set(local[2]+local[3]),key=key)[:k]
            assert sorted(set(part1+part2),key=key)[:k]==exact
            checks+=k
            if name=='overlap':
                wrong=sorted(sum(local,[]),key=key)[:k]
                dup_stats[k].append(k-len(set(wrong)))
            if seed<8:
                con.execute('DELETE FROM records')
                con.executemany('INSERT INTO records VALUES(?,?,?)', ((j,int(i),keys[i]) for j,s in enumerate(shards) for i in s))
                got=[i for i, in con.execute(sql,(k,k))]
                assert got==exact
                checks+=k
        if k==80:
            per=[sorted(map(int,g),key=key)[:20] for g in groups]
            crude=values[sum(per,[])].mean()
            weighted=sum(len(g)*values[a].mean() for g,a in zip(groups,per))/N
            means.append((crude,weighted))
print("population mean",values.mean())
for k,x in stats.items():
    print(k,"global mean",np.mean(x),"RMSE",np.sqrt(np.mean((np.array(x)-values.mean())**2)),
          "replay duplicate slots average",np.mean(dup_stats[k]),"max",max(dup_stats[k]),
          "affected",sum(v>0 for v in dup_stats[k]))
for j,label in enumerate(('equal-local quota','population-weighted local means')):
    v=np.array(means)[:,j]
    print(label,"mean",v.mean(),"RMSE",np.sqrt(np.mean((v-values.mean())**2)))
print('Python',sys.version.split()[0],'NumPy',np.__version__,'SQLite',sqlite3.sqlite_version,'seeds',128,'layouts',len(layouts),'comparisons',checks)

```

Raw deterministic output:

```text
population mean 16.332916666666666
20 global mean 16.148828124999998 RMSE 2.5882548172720443 replay duplicate slots average 0.3984375 max 3 affected 18
80 global mean 16.194628906249996 RMSE 1.3422517729727947 replay duplicate slots average 1.890625 max 9 affected 59
200 global mean 16.2000390625 RMSE 0.7294695278767265 replay duplicate slots average 4.5234375 max 15 affected 105
equal-local quota mean 48.006738281249994 RMSE 31.67476613044527
population-weighted local means mean 16.386061197916668 RMSE 0.41620324489247795
Python 3.12.16 NumPy 2.3.5 SQLite 3.55.0 seeds 128 layouts 3 comparisons 237600
```
