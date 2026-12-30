# Parquet row-group pruning: sorted versus shuffled data

Independent reproducible data-engineering experiment, 30 December 2026. Python 3.12.16, NumPy 2.3.5, PyArrow 25.0.1, Snappy.

32,768 rows with 4,096 integer keys and eight records per key. Compare sorted and shuffled files, four group sizes, four repetitions and nine half-open range predicates. Compare actual min/max eligible groups and filtered results with independent NumPy reference. Executed 32 Parquet files, 288 combinations, 25,984 successful checks.

For [100,101), eight matching rows:

|Group size|Sorted candidate rows|Mean shuffled candidates|Mean sorted bytes|Mean shuffled bytes|
|---:|---:|---:|---:|---:|
|128|128|31328|478456|613540|
|512|512|32768|380957|517525|
|2048|2048|32768|337344|463294|
|8192|8192|32768|292375|371916|

512-row groups: 98.44% fewer candidate rows when sorted. For [1024,1280), 2,048 matching records, sorted files with sizes 128,512,2048 admitted exactly 2,048 candidates; shuffled admitted all 32,768. All filtered results matched reference, including empty and full range.

## Reproduction

```python
import sys
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

print(sys.version.split()[0], np.__version__, pa.__version__)
n = 32768
rng = np.random.default_rng(20261230)
ids = np.arange(n, dtype=np.int32)
key = (ids // 8).astype(np.int32)
amount = rng.integers(-1000, 1001, size=n, dtype=np.int32)
table = pa.table({"id": ids, "key": key, "amount": amount})
ranges = [(-1, 0), (0, 1), (100, 101), (100, 116),
          (1024, 1280), (2047, 2049), (3800, 4096),
          (0, 4096), (4096, 4100)]
total = checks = 0
for size in (128, 512, 2048, 8192):
    for layout in ("sorted", "shuffled"):
        vals = []
        for trial in range(4):
            t = table if layout == "sorted" else table.take(
                pa.array(np.random.default_rng(trial).permutation(n)))
            sink = pa.BufferOutputStream()
            pq.write_table(t, sink, row_group_size=size, compression="snappy")
            b = sink.getvalue()
            pf = pq.ParquetFile(pa.BufferReader(b))
            md = pf.metadata
            assert md.num_rows == n and md.num_row_groups == n // size
            checks += 2
            for lo, hi in ranges:
                expected = ids[(key >= lo) & (key < hi)]
                groups = []
                for g in range(md.num_row_groups):
                    st = md.row_group(g).column(1).statistics
                    assert st.has_min_max and st.null_count == 0
                    checks += 1
                    if st.max >= lo and st.min < hi:
                        groups.append(g)
                candidate = pf.read_row_groups(groups) if groups else t.slice(0, 0)
                got = candidate.filter(pa.compute.and_(
                    pa.compute.greater_equal(candidate["key"], lo),
                    pa.compute.less(candidate["key"], hi)))
                filtered = pq.read_table(pa.BufferReader(b),
                    filters=[("key", ">=", lo), ("key", "<", hi)])
                for r in (got, filtered):
                    a = np.argsort(r["id"].to_numpy())
                    assert np.array_equal(r["id"].to_numpy()[a], expected)
                    assert np.array_equal(r["amount"].to_numpy()[a], amount[expected])
                    checks += 2
                assert candidate.num_rows == size * len(groups)
                checks += 1
                vals.append((lo, hi, len(groups), candidate.num_rows, len(expected), b.size))
                total += 1
        print("size/layout", size, layout, "file_bytes_mean",
              round(np.mean([x[5] for x in vals])))
        for lo, hi in ranges:
            s = [x for x in vals if x[:2] == (lo, hi)]
            print(lo, hi, "mean_groups", np.mean([x[2] for x in s]),
                  "mean_candidate_rows", np.mean([x[3] for x in s]), "matched_rows", s[0][4])
print("cases", total, "checks", checks)
```

Expected summary: cases 288 checks 25984.

Limitations: candidate rows are metadata eligibility, not measured bytes read or speed. Smaller groups improve pruning but may increase overhead. One integer key, no NULL keys, small in-memory files and single compression codec. No upstream defect, submission, merge or endorsement claimed.
