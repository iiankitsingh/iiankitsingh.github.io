# Parquet timestamp precision and timezone preservation

Independent data-engineering reproducibility study · 2026-12-30

PyArrow 25.0.1: 1,080 writer configurations varying timestamp precision, timezone, format version, explicit coercion, truncation permission and Arrow schema metadata.

950 successful round trips; 130 expected precision-loss rejections. 111,350 exact epoch-integer/null comparisons, 110,400 precision bounds, 1,900 schema checks, 1,900 metadata checks and four DST checks passed. Explicit truncation changed 6,600 repeated timestamp observations (1,470 pre-epoch). 285 configurations without schema metadata normalized named timezone to UTC, preserving expected epoch values.

| Conversion | Max absolute loss |
|---|---:|
|ms→us|0 ns|
|us→ms|999,000 ns|
|ns→us|999 ns|
|ns→ms|999,999 ns|
|unchanged|0 ns|

Parquet 2.6 preserved ns natively in tested configurations. Versions 1.0/2.4 defaulted to us, rejecting nonaligned ns even with allow_truncated_timestamps=True if explicit coercion unspecified. Explicit allowed truncation rounded toward zero, including negative epochs.

New York autumn DST: with Arrow schema metadata, 01:30 −04:00 and 01:30 −05:00; without, 05:30 UTC and 06:30 UTC. Distinct instants preserved; local timezone interpretation requires metadata.

## Reproduce

Python 3.12.16, PyArrow 25.0.1; two identical runs, memory buffers.

```python
import sys, random
from collections import Counter
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from itertools import product
import pyarrow as pa
import pyarrow.parquet as pq

scale={"ms":10**6,"us":10**3,"ns":1}
epoch=datetime(1970,1,1,tzinfo=timezone.utc)
def seconds(stamp):
    d=datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc)-epoch
    return d.days*86400+d.seconds

anchors=[seconds(s) for s in (
    "1969-12-31T23:59:59","1970-01-01T00:00:00",
    "2024-03-10T06:59:59","2024-03-10T07:00:00",
    "2024-11-03T05:30:00","2024-11-03T06:30:00",
    "2024-03-31T00:59:59","2024-03-31T01:00:00",
    "2024-10-27T00:59:59","2024-10-27T01:00:00")]
rng=random.Random(20261230)
anchors += [rng.randrange(-2_000_000_000,2_000_000_000) for _ in range(10)]
zones=(None,"UTC","America/New_York","Europe/Berlin","Asia/Kolkata")
metrics=Counter()
max_loss=Counter()
by_config=Counter()

def trunc_div(a,b):
    return a//b if a>=0 else -((-a)//b)

for unit,zone,version,coerce,allow,store,aligned in product(
    scale,zones,("1.0","2.4","2.6"),(None,"ms","us"),
    (False,True),(False,True),(False,True)):
    f=scale[unit]
    offsets=(-2_000_000,-1_000_000,0,1_000_000,2_000_000)
    if not aligned:
        offsets=tuple(sorted(set(offsets+(-999_999//f*f,-f,f,999_999//f*f))))
    values=[(a*10**9+o)//f for a,o in product(anchors,offsets)]+[None]
    expected_unit=coerce or ("us" if unit=="ns" and version!="2.6" else unit)
    denom=scale[expected_unit]
    nanos=[None if v is None else v*f for v in values]
    expected=[None if v is None else trunc_div(v,denom) for v in nanos]
    lossy=any(v is not None and v%denom!=0 for v in nanos)
    rejects=lossy and not (allow and coerce is not None)
    table=pa.table({"t":pa.array(values,pa.int64()).cast(pa.timestamp(unit,tz=zone))})
    sink=pa.BufferOutputStream()
    metrics["configurations"]+=1
    try:
        pq.write_table(table,sink,version=version,coerce_timestamps=coerce,
                       allow_truncated_timestamps=allow,store_schema=store,row_group_size=13)
    except pa.ArrowInvalid as exc:
        assert rejects and "would lose data" in str(exc)
        metrics["strict_rejections"]+=1
        by_config[unit,version,coerce,allow,"rejected"]+=1
        continue
    assert not rejects
    buf=sink.getvalue()
    out=pq.read_table(pa.BufferReader(buf))
    typename=out.schema.field("t").type
    want_zone=zone if store or zone is None else "UTC"
    assert (typename.unit,typename.tz)==(expected_unit,want_zone)
    metrics["schema_checks"]+=2
    got=out["t"].cast(pa.int64()).to_pylist()
    assert got==expected
    metrics["integer_oracle_checks"]+=len(got)
    meta=pq.ParquetFile(pa.BufferReader(buf)).metadata
    assert meta.num_rows==len(got)
    assert meta.num_row_groups==(len(got)+12)//13
    metrics["metadata_checks"]+=2
    metrics["successful_roundtrips"]+=1
    by_config[unit,version,coerce,allow,"roundtrip"]+=1
    for source,target in zip(nanos,got):
        if source is None: continue
        loss=abs(source-target*denom)
        max_loss[unit,expected_unit]=max(max_loss[unit,expected_unit],loss)
        assert loss<max(f,denom)
        metrics["precision_checks"]+=1
        if loss:
            metrics["changed_instants"]+=1
            if source<0: metrics["changed_pre_epoch_instants"]+=1
    if not store and zone not in (None,"UTC"):
        metrics["zone_name_normalized"]+=1

a=[seconds("2024-11-03T05:30:00"),seconds("2024-11-03T06:30:00")]
t=pa.table({"t":pa.array([i*10**6 for i in a],pa.int64()).cast(pa.timestamp("us",tz="America/New_York"))})
for store in (False,True):
    sink=pa.BufferOutputStream()
    pq.write_table(t,sink,store_schema=store)
    out=pq.read_table(pa.BufferReader(sink.getvalue()))
    got=out["t"].to_pylist()
    expected=[datetime.fromtimestamp(v,timezone.utc).astimezone(ZoneInfo("America/New_York" if store else "UTC")) for v in a]
    assert [(x.isoformat(),x.utcoffset()) for x in got]==[(x.isoformat(),x.utcoffset()) for x in expected]
    metrics["dst_checks"]+=len(got)
    print("DST store_schema",store,[x.isoformat() for x in got])

print(sys.version.split()[0],pa.__version__)
print(dict(sorted(metrics.items())))
print("maximum instant error (ns)",dict(sorted(max_loss.items())))
for k,v in by_config.items():
    if k[:1]==("ns",) and k[1] in ("1.0","2.6"): print(*k,v)
```

Verified output excerpt:

```text
DST store_schema False ['2024-11-03T05:30:00+00:00', '2024-11-03T06:30:00+00:00']
DST store_schema True ['2024-11-03T01:30:00-04:00', '2024-11-03T01:30:00-05:00']
3.12.16 25.0.1
{'changed_instants': 6600, 'changed_pre_epoch_instants': 1470, 'configurations': 1080, 'dst_checks': 4, 'integer_oracle_checks': 111350, 'metadata_checks': 1900, 'precision_checks': 110400, 'schema_checks': 1900, 'strict_rejections': 130, 'successful_roundtrips': 950, 'zone_name_normalized': 285}
maximum instant error (ns) {('ms', 'ms'): 0, ('ms', 'us'): 0, ('ns', 'ms'): 999999, ('ns', 'ns'): 0, ('ns', 'us'): 999, ('us', 'ms'): 999000, ('us', 'us'): 0}
```

## Limitations

Controlled Arrow→Parquet→Arrow round trips with bounded synthetic integer timestamps, five timezone settings and one version. Not evidence of cross-engine interoperability, leap seconds, overflow, or ambiguous local wall-time parsing. Repeated observations across configurations are not independent. No upstream defect report, contribution or peer-reviewed publication.
