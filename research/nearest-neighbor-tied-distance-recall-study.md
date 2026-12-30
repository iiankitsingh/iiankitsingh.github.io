# Nearest-neighbor evaluation under tied distances

Independent synthetic benchmark note, December 2026. Not an assessment of any specific production vector index or upstream defect.

## Why evaluate ties?

Exact nearest-neighbor sets are not unique when records have equal distance at the cutoff. A benchmark based solely on one reference ID order may penalize a different, equally optimal set. A distance-threshold score alone may also give full credit to a result that omits a strictly closer record.

For a query, define t as the kth smallest distance, L as IDs with distance <t, B as IDs with distance =t, k as desired result size, and C as a candidate set of k distinct valid IDs. Compute three scores:

1. Fixed-ID overlap: overlap with reference top-k sorted by distance and stable ID, divided by k.
2. Threshold hit rate: count of candidates at distance ≤t, divided by k.
3. Maximum valid-set overlap: (|C∩L| + min(|C∩B|, k-|L|))/k.

The third score equals the greatest possible overlap with any optimal exact top-k set: every valid set includes all strict neighbors and exactly k-|L| boundary records. If an application demands reproducible ID tie-breaking, use the fixed-ID metric instead. If label or downstream semantics matter, equal geometric distance does not imply identical task utility.

## Experimental design

Generate 384 records and 96 independent queries for each combination of dimension (2, 8, 32) and integer coordinate alphabet size (2, 4, 16). Use exact int64 squared Euclidean distances, k∈{5,10,20}. Compare the stable exact reference to an exact result from a randomly permuted tie order. Where possible, remove one strict neighbor and replace it with an unused boundary neighbor (a deliberately defective set). Also replace a single selected boundary record with a strictly farther record. These are controlled synthetic candidate sets, not ANN algorithm throughput benchmarks.

| Dimension | Levels | k | Queries with unused boundary IDs | Mean fixed-ID overlap (exact candidates) | Mean valid-set overlap | Strict-omission tests | Farther-replacement tests |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 5 | 96/96 | 0.05417 | 1.00000 | 0 | 96 |
| 2 | 2 | 10 | 96/96 | 0.10937 | 1.00000 | 0 | 96 |
| 2 | 2 | 20 | 96/96 | 0.22031 | 1.00000 | 0 | 96 |
| 2 | 4 | 5 | 96/96 | 0.21250 | 1.00000 | 0 | 96 |
| 2 | 4 | 10 | 96/96 | 0.40937 | 1.00000 | 0 | 96 |
| 2 | 4 | 20 | 78/96 | 0.85729 | 1.00000 | 3 | 96 |
| 2 | 16 | 5 | 82/96 | 0.77083 | 1.00000 | 68 | 96 |
| 2 | 16 | 10 | 80/96 | 0.88958 | 1.00000 | 78 | 96 |
| 2 | 16 | 20 | 80/96 | 0.94010 | 1.00000 | 80 | 96 |
| 8 | 2 | 5 | 95/96 | 0.57500 | 1.00000 | 81 | 96 |
| 8 | 2 | 10 | 91/96 | 0.75104 | 1.00000 | 82 | 96 |
| 8 | 2 | 20 | 95/96 | 0.72604 | 1.00000 | 95 | 96 |
| 8 | 4 | 5 | 77/96 | 0.87500 | 1.00000 | 76 | 96 |
| 8 | 4 | 10 | 78/96 | 0.91354 | 1.00000 | 78 | 96 |
| 8 | 4 | 20 | 86/96 | 0.92552 | 1.00000 | 86 | 96 |
| 8 | 16 | 5 | 4/96 | 0.99792 | 1.00000 | 4 | 96 |
| 8 | 16 | 10 | 15/96 | 0.99375 | 1.00000 | 15 | 96 |
| 8 | 16 | 20 | 15/96 | 0.99531 | 1.00000 | 15 | 96 |
| 32 | 2 | 5 | 73/96 | 0.83958 | 1.00000 | 71 | 96 |
| 32 | 2 | 10 | 83/96 | 0.85208 | 1.00000 | 83 | 96 |
| 32 | 2 | 20 | 88/96 | 0.88594 | 1.00000 | 88 | 96 |
| 32 | 4 | 5 | 39/96 | 0.95833 | 1.00000 | 39 | 96 |
| 32 | 4 | 10 | 49/96 | 0.96354 | 1.00000 | 49 | 96 |
| 32 | 4 | 20 | 68/96 | 0.96771 | 1.00000 | 68 | 96 |
| 32 | 16 | 5 | 3/96 | 0.99792 | 1.00000 | 3 | 96 |
| 32 | 16 | 10 | 6/96 | 0.99688 | 1.00000 | 6 | 96 |
| 32 | 16 | 20 | 10/96 | 0.99635 | 1.00000 | 10 | 96 |

In the coarsest 2D binary example with k=5, stable-ID overlap averaged just 0.05417 even though every candidate set achieved the optimal total distance. Maximum valid-set overlap was 1 for all 2,592 query-configuration pairs. For the strict-omission controls, threshold hit rate remained 1 even when a strictly closer record was missing; maximum valid-set overlap fell to 1-1/k. For the farther-replacement controls both distance threshold and valid-set overlap fell to 1-1/k. For example, distances [0,1,1,1,2], k=2, candidate IDs [1,2] yield fixed-ID overlap 0.5, threshold hit rate 1, and maximum valid-set overlap 0.5; ID 0 was omitted.

## Validation and limitations

Python 3.12.16, NumPy 2.3.5; two executions produced identical text. Each execution included 2,592 query-config pairs and 27,921 explicit assertions, including exhaustive enumeration of candidate sets and minimum-total-distance optimal sets across 100 small random fixtures with three k values (12,600 enumerated candidate comparisons). Duplicate/out-of-range IDs and insufficient outputs are rejected, not credited. Integer coordinates deliberately emphasize exact ties; floating-point tie tolerance, metric-specific equivalence, and real-world label or ranking utility require separate definitions. Workload characteristics do not establish ANN speed or production error rates. Background: [scikit-learn nearest-neighbor notes](https://scikit-learn.org/stable/modules/neighbors.html); [ANN-Benchmarks implementation of threshold-based recall](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/plotting/metrics.py).

## Reproduce

Save as `study.py` and run twice with the above Python and NumPy versions.

```python
import itertools, sys
import numpy as np
rng=np.random.default_rng(20261231)
checks=0
def scores(d,k,ids):
    if len(ids)!=k or len(set(ids))!=k or any(i<0 or i>=len(d) for i in ids):
        raise ValueError("expected k distinct valid record IDs")
    fixed=np.argsort(d,kind="stable")[:k]
    t=d[fixed[-1]]
    low=set(np.flatnonzero(d<t)); boundary=set(np.flatnonzero(d==t))
    C=set(ids); v=len(C&low)+min(len(C&boundary),k-len(low))
    return len(C&set(fixed))/k, sum(d[i]<=t for i in C)/k, v/k
# Exhaustive independent oracle over valid exact sets for 100 small fixtures.
for rep in range(100):
    d=rng.integers(0,5,8)
    for k in (2,4,6):
        all_sets=list(itertools.combinations(range(len(d)),k))
        optimum=min(sum(d[list(c)]) for c in all_sets)
        valid=[set(c) for c in all_sets if sum(d[list(c)])==optimum]
        for ids in all_sets:
            assert scores(d,k,ids)[2]==max(len(set(ids)&c) for c in valid)/k
            checks+=1
# Explicit validation and missed strict neighbor counterexample.
d=np.array([0,1,1,1,2])
assert scores(d,2,[1,2])==(0.5,1,0.5)
for bad in ([0,0],[0,5],[-1,1],[0]):
    try: scores(d,2,bad)
    except ValueError: checks+=1
    else: raise AssertionError("malformed candidate accepted")
print("explicit counterexample",scores(d,2,[1,2]))
checks+=1
queries=0
for dim in (2,8,32):
  for levels in (2,4,16):
    X=rng.integers(0,levels,(384,dim),dtype=np.int64)
    Q=rng.integers(0,levels,(96,dim),dtype=np.int64)
    D=((X[None,:,:]-Q[:,None,:])**2).sum(axis=2)
    for k in (5,10,20):
        tie_records=[]; faulty=[]; far=[]
        ambiguity=0
        for d in D:
            idx=np.argsort(d,kind="stable")[:k]
            t=d[idx[-1]]
            assert sum(d[idx])==sum(sorted(map(int,d))[:k])
            checks+=1
            perm=rng.permutation(len(d))
            alt=perm[np.argsort(d[perm],kind="stable")[:k]]
            s=scores(d,k,alt)
            assert s[1]==s[2]==1.
            checks+=2
            tie_records.append(s)
            extra=set(np.flatnonzero(d==t))-set(alt)
            strict=[i for i in alt if d[i]<t]
            ambiguity+=bool(extra)
            if extra and strict:
                bad=alt.copy()
                bad[np.where(bad==strict[0])[0][0]]=min(extra)
                v=scores(d,k,bad)
                assert v[1]==1 and np.isclose(v[2],1-1/k)
                faulty.append(v)
                checks+=2
            farther=np.flatnonzero(d>t)
            if len(farther):
                bad=alt.copy();bad[-1]=farther[0]
                v=scores(d,k,bad)
                assert np.isclose(v[1],1-1/k) and np.isclose(v[2],1-1/k)
                far.append(v)
                checks+=2
            queries+=1
        mean=np.mean(tie_records,axis=0)
        fmt=lambda v: f"{v:.5f}"
        print(f"| {dim} | {levels} | {k} | {ambiguity}/96 | {fmt(mean[0])} | {fmt(mean[2])} | {len(faulty)} | {len(far)} |")
print("Python",sys.version.split()[0],"NumPy",np.__version__,"query-config pairs",queries,"explicit checks",checks)

```
