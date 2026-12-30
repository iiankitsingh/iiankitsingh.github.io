# Decimal128 precision and Parquet round-trip conformance

Independent numerical study | December 30, 2026

## Abstract

This study examines whether PyArrow preserves exact fixed-point decimal values when writing and reading Parquet files, and how decimal precision and scale boundaries affect construction and casting. Synthetic signed integers provide an exact reference without introducing binary floating-point conversion errors.

## Results

Using Python 3.12.16 and PyArrow 25.0.1, two identical deterministic executions produced:

| Measurement | Result per execution |
|---|---:|
| Decimal array configurations | 52 |
| Initial array value checks | 1,664 |
| Parquet round trips | 312 |
| Round-trip value checks | 9,984 |
| Exact non-null decimal tuple checks | 9,672 |
| Expected precision-overflow rejections | 52 |
| Exact constructor rescaling checks | 52 |
| Expected inexact constructor rejections | 52 |
| Exact safe cast checks | 98 |
| Expected inexact safe cast rejections | 228 |
| Explicit unsafe cast checks | 326 |
| Values changed by unsafe truncation | 228 |

All assertions passed, and both executions returned identical results.

| Parquet physical representation | Round trips |
|---|---:|
| FIXED_LEN_BYTE_ARRAY | 210 |
| INT32 | 66 |
| INT64 | 36 |

Exact decimal values, scale, and null placement survived every tested round trip, including precision 38. By contrast, explicitly disabling cast safety allowed 228 of 326 tested values to change through truncation toward zero. This is a deliberate conversion trade-off rather than evidence of a software defect.

## Methodology

Nine precision values spanning 1–38 digits were tested with zero, intermediate, and maximum scale. Two deterministic seeds supplied signed random values alongside zero, null, and precision-boundary controls.

Each configuration was serialized using uncompressed Parquet, Snappy, and Zstandard, with decimal integer storage enabled and disabled. Values were generated directly as Python Decimal tuples from integer coefficients, avoiding conversion through floating-point numbers and decimal-context rounding.

Safe scale reduction was checked against an integer divisibility oracle. Explicit unsafe casts were compared against exact integer truncation toward zero.

## Reproduction

Run the following as a Python script with PyArrow 25.0.1 installed:

```python
import sys, random
from collections import Counter
from decimal import Decimal
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

def dec(i,s):
    return Decimal((int(i<0), tuple(map(int,str(abs(i)))), -s))

def ints(p, seed):
    m=10**p-1
    rng=random.Random(seed+p)
    return [None,0,1,-1,m,-m,m-1,-m+1]+[rng.randrange(-m,m+1) for _ in range(24)]

def expect_error(fn):
    try: fn()
    except pa.ArrowInvalid: return
    raise AssertionError("expected ArrowInvalid")

print("Python",sys.version.split()[0],"PyArrow",pa.__version__)
c=Counter(); physical=Counter()
for p in (1,2,4,9,10,18,19,28,38):
    for s in sorted({0,p//2,p}):
        for seed in (901,902):
            raw=ints(p,seed)
            expected=[None if i is None else dec(i,s) for i in raw]
            typ=pa.decimal128(p,s)
            arr=pa.array(expected,type=typ)
            assert arr.to_pylist()==expected
            c["array_configs"]+=1
            c["array_values"]+=len(raw)
            table=pa.table({"value":arr})
            for compression in ("NONE","snappy","zstd"):
                for integer_storage in (False,True):
                    sink=pa.BufferOutputStream()
                    pq.write_table(table,sink,compression=compression,
                                   store_decimal_as_integer=integer_storage)
                    buf=sink.getvalue()
                    pf=pq.ParquetFile(pa.BufferReader(buf))
                    out=pf.read()
                    assert out.schema==table.schema
                    actual=out.column("value").to_pylist()
                    for x,y in zip(actual, expected):
                        assert x==y
                        if y is not None:
                            assert x.as_tuple()==y.as_tuple()
                    physical[pf.schema.column(0).physical_type]+=1
                    c["roundtrips"]+=1
                    c["value_checks"]+=len(raw)
                    c["tuple_checks"]+=sum(i is not None for i in raw)

for p in (1,2,4,9,10,18,19,28,38):
    for s in sorted({0,p//2,p}):
        typ=pa.decimal128(p,s)
        for i in (10**p,-10**p):
            expect_error(lambda:pa.array([dec(i,s)],type=typ))
            c["precision_rejects"]+=1
        for i in (1,-1):
            assert pa.array([dec(i*10,s+1)],type=typ).to_pylist()==[dec(i,s)]
            c["constructor_exact"]+=1
            expect_error(lambda:pa.array([dec(i,s+1)],type=typ))
            c["constructor_inexact_rejects"]+=1

for p in (2,4,9,10,18,19,28,38):
    for s in sorted({1,p//2,p}):
        for d in sorted({1,s}):
            factor=10**d
            src=pa.decimal128(p,s); dst=pa.decimal128(p,s-d)
            limit=10**p-1
            raw=[0,1,-1,factor-1,-factor+1,factor,-factor,limit,-limit]
            raw=[i for i in raw if abs(i)<=limit]
            for i in raw:
                arr=pa.array([dec(i,s)],type=src)
                q=(abs(i)//factor)*(-1 if i<0 else 1)
                expected=dec(q,s-d)
                if i%factor==0:
                    assert pc.cast(arr,dst,safe=True).to_pylist()==[expected]
                    c["safe_exact_casts"]+=1
                else:
                    expect_error(lambda:pc.cast(arr,dst,safe=True))
                    c["safe_inexact_rejects"]+=1
                assert pc.cast(arr,dst,safe=False).to_pylist()==[expected]
                c["unsafe_truncation_checks"]+=1
                if i%factor: c["unsafe_changed_values"]+=1

print(dict(c))
print("Parquet physical representations",dict(physical))
```

Observed output from both executions:

```text
Python 3.12.16 PyArrow 25.0.1
{'array_configs': 52, 'array_values': 1664, 'roundtrips': 312, 'value_checks': 9984, 'tuple_checks': 9672, 'precision_rejects': 52, 'constructor_exact': 52, 'constructor_inexact_rejects': 52, 'safe_exact_casts': 98, 'unsafe_truncation_checks': 326, 'safe_inexact_rejects': 228, 'unsafe_changed_values': 228}
Parquet physical representations {'FIXED_LEN_BYTE_ARRAY': 210, 'INT32': 66, 'INT64': 36}
```

## Implications and limitations

For fixed-point data, declare precision and scale deliberately, retain safe casts when reducing scale, and apply an explicit business rounding rule before conversion when necessary. The 228 truncation cases illustrate why disabling cast safety changes numerical semantics.

These results concern one PyArrow version, nonnegative decimal scales, Decimal128, and small synthetic tables read back through PyArrow itself. They do not establish cross-engine interoperability, compatibility with older releases, compression efficiency, performance, Decimal256 behavior, or findings about production financial systems.

This is independently executed conformance research, not an upstream Apache Arrow submission or a reported defect.
