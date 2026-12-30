# PyArrow Parquet dictionary encoding: cardinality, compression and order

**Scope:** Independent reproducible data-engineering study, not an upstream bug report or PR. PyArrow 25.0.1, NumPy 2.3.5.

## Experiment

Single-column synthetic string tables with 32,768 rows, fixed-width 29-character tokens and approximately 3% nulls. Four cardinalities (16, 256, 4096, 32768), uniform and skewed categorical sampling, plus unique-nonnull control; three seeds, random and lexicographically sorted order, two row-group sizes (4096 and 32768), three codecs (none, Snappy, Zstd), dictionary on/off. Each pass comprises 324 paired configurations, 648 roundtrips and 21,233,664 checked values. All exact table, schema, null, order, row-group and encoding metadata checks passed. Two complete passes gave identical file sizes and SHA-256 hashes.

## Findings

| Synthetic distribution | Compression | Median saving with dictionary |
|---|---|---:|
| 16 categories uniform | None | 98.90% |
| 16 categories uniform | Snappy | 87.70% |
| 16 categories uniform | Zstd | 36.10% |
| 4096 categories uniform | None | 83.00% |
| 4096 categories uniform | Snappy | 18.61% |
| 4096 categories uniform | Zstd | -10.50% |
| Unique nonnull | None | -5.12% |
| Unique nonnull | Snappy | -5.50% |
| Unique nonnull | Zstd | -10.09% |

Dictionary encoding reduced file size in 234/324 paired configurations and increased it in 90. It increased size in all 36 unique-nonnull comparisons. For uniform 4096 categories with Zstd, median savings varied considerably:

| Order | Row-group size | Median saving |
|---|---:|---:|
| Random | 4096 | 0.58% |
| Random | 32768 | 61.90% |
| Sorted | 4096 | -24.80% |
| Sorted | 32768 | -22.24% |

Category repetition, ordering, row-group boundaries and compression interact; global cardinality alone cannot select an optimal encoding. Test representative tables with the intended codec and row groups before changing production defaults. Results cover single-column synthetic fixed-width ASCII, three seeds, default codec levels, one Arrow version; no timing or memory benchmarks. Dictionary-page metadata shows the dictionary was present, not that every data page was dictionary encoded.

Primary reference: [Apache Arrow 25.0 Parquet documentation](https://arrow.apache.org/docs/25.0/python/parquet.html).

## Reproduce

Save as audit.py and run using Python with PyArrow 25.0.1 and NumPy 2.3.5. In-memory buffers, no external files or network.

```python
import hashlib
from collections import defaultdict
from statistics import median
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N = 32768
SEEDS = (20261230, 20261231, 20270101)
CASES = [
    (k, d)
    for k in (16, 256, 4096, 32768)
    for d in ("uniform", "skew")
] + [(N, "unique")]
CODECS = ("NONE", "snappy", "zstd")
GROUPS = (4096, N)
ORDERS = ("random", "sorted")


def fixture(seed, k, dist, order):
    rng = np.random.default_rng(np.random.SeedSequence([seed, k, 0]))
    vocab = [rng.bytes(12).hex() + f"{i:05d}" for i in range(k)]
    if dist == "unique":
        idx = rng.permutation(N)
    elif dist == "uniform":
        idx = rng.integers(k, size=N)
    else:
        idx = rng.integers(k, size=N)
        hot = rng.random(N) < .9
        idx[hot] = rng.integers(max(1, k // 10), size=hot.sum())
    absent = rng.random(N) < .03
    vals = [None if m else vocab[int(i)] for i, m in zip(idx, absent)]
    if order == "sorted":
        vals.sort(key=lambda x: (x is None, x or ""))
    return (
        pa.table({"label": pa.array(vals, type=pa.string())}),
        len(set(vals) - {None}),
    )


def write_read(table, codec, rg, dictionary):
    out = pa.BufferOutputStream()
    pq.write_table(
        table, out, row_group_size=rg, compression=codec,
        use_dictionary=dictionary, version="2.6",
        data_page_version="1.0", dictionary_pagesize_limit=1024*1024,
        write_statistics=True,
    )
    buf = out.getvalue()
    reader = pq.ParquetFile(pa.BufferReader(buf))
    actual = reader.read(use_threads=False)
    assert actual.equals(table, check_metadata=True)
    assert reader.metadata.num_rows == N
    assert reader.metadata.num_row_groups == N // rg
    for i in range(reader.metadata.num_row_groups):
        col = reader.metadata.row_group(i).column(0)
        assert (
            col.compression.upper() in (codec.upper(), "UNCOMPRESSED")
            if codec == "NONE"
            else col.compression.upper() == codec.upper()
        )
        assert col.has_dictionary_page == dictionary
        assert ("RLE_DICTIONARY" in col.encodings) == dictionary
    return len(buf), hashlib.sha256(buf).hexdigest()


def run():
    assert all(pa.Codec.is_available(c) for c in CODECS if c != "NONE")
    print("pyarrow", pa.__version__, "numpy", np.__version__,
          "N", N, "seeds", SEEDS)
    rows = []
    for k, d in CASES:
        for s in SEEDS:
            for o in ORDERS:
                table, obs = fixture(s, k, d, o)
                for rg in GROUPS:
                    for c in CODECS:
                        plain, dp = write_read(table, c, rg, False)
                        dictionary, dd = write_read(table, c, rg, True)
                        rows.append((k, d, s, o, rg, c, obs,
                                     plain, dictionary, dp, dd))
    digest = hashlib.sha256(repr(rows).encode()).hexdigest()
    print("pairs", len(rows), "roundtrips", 2*len(rows),
          "values_checked", 2*len(rows)*N, "manifest_sha256", digest)
    bins = defaultdict(list)
    for r in rows:
        bins[r[:2] + (r[5],)].append(r)
    print("K,distribution,codec,realized_distinct_median,"
          "plain_bytes_median,dict_bytes_median,median_saving_pct,"
          "dict_smaller,dict_larger")
    for k, d in CASES:
        for c in CODECS:
            rr = bins[k, d, c]
            print(
                f"{k},{d},{c},{median(x[6] for x in rr):.0f},"
                f"{median(x[7] for x in rr):.0f},"
                f"{median(x[8] for x in rr):.0f},"
                f"{median(100*(1-x[8]/x[7]) for x in rr):.2f},"
                f"{sum(x[8]<x[7] for x in rr)},"
                f"{sum(x[8]>x[7] for x in rr)}"
            )
    print("K4096 uniform row-group/order interaction, median saving pct over 3 seeds")
    for c in CODECS:
        for o in ORDERS:
            for rg in GROUPS:
                rr = [r for r in rows if r[:2] == (4096, "uniform")
                      and r[3:6] == (o, rg, c)]
                print(f"{c},{o},{rg},"
                      f"{median(100*(1-x[8]/x[7]) for x in rr):.2f}")
    print("total dict smaller", sum(r[8]<r[7] for r in rows),
          "larger", sum(r[8]>r[7] for r in rows),
          "equal", sum(r[8]==r[7] for r in rows))
    return rows


if __name__ == "__main__":
    a = run()
    b = run()
    assert a == b
    print("Byte-level SHA256, sizes, and counts equal across both passes; "
          "all roundtrips and metadata assertions passed.")
```

Recorded output (same both passes):

```text
pyarrow 25.0.1 numpy 2.3.5 N 32768 seeds (20261230, 20261231, 20270101)
pairs 324 roundtrips 648 values_checked 21233664 manifest_sha256 e09a8a9e4b602054844c0c829e6f32f6bc1abe2109cfdb8d8857b8705415363f
K,distribution,codec,realized_distinct_median,plain_bytes_median,dict_bytes_median,median_saving_pct,dict_smaller,dict_larger
16,uniform,NONE,16,1051992,11568,98.90,12,0
16,uniform,snappy,16,78112,11220,87.70,12,0
16,uniform,zstd,16,24394,11020,36.10,9,3
16,skew,NONE,16,1051114,8812,99.16,12,0
16,skew,snappy,16,60220,7144,88.80,12,0
16,skew,zstd,16,8927,5484,21.07,9,3
256,uniform,NONE,256,1051585,27820,97.36,12,0
256,uniform,snappy,256,136290,26582,81.02,12,0
256,uniform,zstd,256,39997,23306,13.86,6,6
256,skew,NONE,256,1051599,27765,97.36,12,0
256,skew,snappy,256,111672,26498,78.22,12,0
256,skew,zstd,256,34538,18072,16.47,6,6
4096,uniform,NONE,4094,1051686,178835,83.00,12,0
4096,uniform,snappy,4094,467156,154776,18.61,12,0
4096,uniform,zstd,4094,185726,100686,-10.50,6,6
4096,skew,NONE,2405,1051554,109213,89.61,12,0
4096,skew,snappy,2405,237207,98599,37.13,12,0
4096,skew,zstd,2405,79584,65489,0.00,6,6
32768,uniform,NONE,20321,1052790,730036,30.62,12,0
32768,uniform,snappy,20321,748756,632512,-2.20,3,9
32768,uniform,zstd,20321,403800,376744,-9.69,3,9
32768,skew,NONE,5957,1051669,242908,76.88,12,0
32768,skew,snappy,5957,489652,210478,13.75,12,0
32768,skew,zstd,5957,204802,132150,-8.42,6,6
32768,unique,NONE,31822,1053178,1107123,-5.12,0,12
32768,unique,snappy,31822,898672,951878,-5.50,0,12
32768,unique,zstd,31822,498706,547893,-10.09,0,12
K4096 uniform row-group/order interaction, median saving pct over 3 seeds
NONE,random,4096,31.20
NONE,random,32768,82.29
NONE,sorted,4096,84.07
NONE,sorted,32768,83.71
snappy,random,4096,16.39
snappy,random,32768,77.97
snappy,sorted,4096,17.37
snappy,sorted,32768,19.54
zstd,random,4096,0.58
zstd,random,32768,61.90
zstd,sorted,4096,-24.80
zstd,sorted,32768,-22.24
total dict smaller 234 larger 90 equal 0
Byte-level SHA256, sizes, and counts equal across both passes; all roundtrips and metadata assertions passed.
```
