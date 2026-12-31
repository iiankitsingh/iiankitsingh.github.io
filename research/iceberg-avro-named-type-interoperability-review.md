# Independent review: repeated Avro named types in PyIceberg

**Scope:** schema-conversion interoperability, not a new upstream PR. Review of [issue #4116](https://github.com/apache/iceberg-python/issues/4116) and [PR #4119](https://github.com/apache/iceberg-python/pull/4119) by ozenyunus35. Automated development assistance was used; not peer reviewed, endorsed, or merged upstream.

## Revisions and environment

- [Base conversion module](https://github.com/apache/iceberg-python/blob/2ecd87b222f5c7fe020c93816f8c3830412b7034/pyiceberg/utils/schema_conversion.py), blob `f19ff602611a51240f98990c7cea0d763fffa28c`.
- [PR conversion module](https://github.com/ozenyunus35/iceberg-python/blob/91d123abc6430ecddcfa5f1cf63a8640e998087d/pyiceberg/utils/schema_conversion.py), blob `02004a08c7e0054e08e2224998f051091bbad84d`.
- Both modules loaded separately against released PyIceberg 0.12.0, fastavro 1.16.0, Python 3.12 (Linux). Not a build of the entire branches.

## Results

25 type configurations (18 decimal precision/scale pairs, 6 fixed lengths, 1 UUID), crossed with four combinations of required/optional fields. 100 fixtures per named-type condition, plus four plain-string controls. Each of the 1,104 checks per revision was repeated in two independent runs; stdout byte-identical (SHA-256 `cb3921035f33b2a80c66dcc96b6e88e1460358f34e2d473fe8b1acc00cacfbdc`).

| Check | Base | PR |
|---|---:|---:|
| Reads reference form | 0/100 | 100/100 |
| Reads legacy repeated definition | 100/100 | 100/100 |
| Reads unique definitions | 100/100 | 100/100 |
| Strict fastavro parse of emitted flat, struct, list and map schemas | 0/400 | 400/400 |
| PyIceberg schema round-trip across those shapes | 400/400 | 400/400 |
| Plain-string controls | 4/4 | 4/4 |
| **Total** | **604/1,104** | **1,104/1,104** |

The existing PR addresses the tested cases: a single named-type definition referenced by subsequent ordinary fields is understood, and emitted repeated fixed, decimal and UUID types are accepted by fastavro. Legacy repeated full definitions still convert and all tested round-trips remain identical. The base failures were 100 TypeError and 400 SchemaParseException.

Limitations: deterministic synthetic schema tests only. No file/manifest data round-trips, namespace resolution, full integration suite, performance measurements, or production claims. The PR was open and reported not mergeable when checked on 2026-12-31; this evidence independently supports the original author's implementation within the tested scope, rather than competing with it.

## Replay

Save the two pinned source modules above as `base.py` and `candidate.py` in an isolated directory. Install `pyiceberg==0.12.0` and `fastavro==1.16.0`, then save this harness as `check.py` and run `python check.py`.

```python
import base, candidate, copy, json, collections
from fastavro import parse_schema
from pyiceberg.schema import Schema
from pyiceberg.types import NestedField, DecimalType, FixedType, UUIDType, StringType, StructType, ListType, MapType
from pyiceberg.utils.decimal import decimal_required_bytes
import pyiceberg, fastavro
print(pyiceberg.__version__,fastavro.__version__)
counts=collections.Counter(); failures=collections.Counter()
def check(group, mod, fn):
    counts[group,mod.__name__,'total']+=1
    try:
        assert fn()
        counts[group,mod.__name__,'ok']+=1
    except Exception as e:
        failures[group,mod.__name__,type(e).__name__]+=1
def field(name, id, typ, required):
    return NestedField(id,name,typ,required=required)
cases=[]
for p in [3,9,10,18,20,38]:
    for s in [0,p//2,p]:
        t=DecimalType(p,s)
        cases.append((t,{'type':'fixed','name':'sample_decimal','size':decimal_required_bytes(p),'logicalType':'decimal','precision':p,'scale':s}))
for n in [1,2,3,8,16,32]:
    cases.append((FixedType(n),{'type':'fixed','name':'sample_fixed','size':n}))
cases.append((UUIDType(),{'type':'fixed','name':'sample_uuid','size':16,'logicalType':'uuid'}))
for typ,d in cases:
    for a in [True,False]:
        for b in [True,False]:
            expected=Schema(field('a',1,typ,a),field('b',2,typ,b),schema_id=1)
            def af(name,id,t,req):
                out={'name':name,'field-id':id,'type':t if req else ['null',t]}
                if not req:out['default']=None
                return out
            variants={'reference':d['name'],'legacy_repeat':copy.deepcopy(d),'unique_definition':dict(d,name=d['name']+'_2')}
            for label,ref in variants.items():
                av={'type':'record','name':'root','fields':[af('a',1,copy.deepcopy(d),a),af('b',2,ref,b)]}
                if label!='legacy_repeat':parse_schema(copy.deepcopy(av))
                for m in [base,candidate]:
                    check(label,m,lambda:m.AvroSchemaConversion().avro_to_iceberg(copy.deepcopy(av))==expected)
            for kind,schema in [('flat',expected),('struct',Schema(field('a',1,typ,a),field('b',2,StructType(field('c',3,typ,b)),True),schema_id=1)),('list',Schema(field('a',1,typ,a),field('b',2,ListType(element_id=3,element_type=typ,element_required=True),b),schema_id=1)),('map',Schema(field('a',1,typ,a),field('b',2,MapType(key_id=3,key_type=typ,value_id=4,value_type=typ,value_required=True),b),schema_id=1))]:
                for m in [base,candidate]:
                    cv=m.AvroSchemaConversion()
                    av=cv.iceberg_to_avro(schema,'root')
                    check('write_'+kind,m,lambda:bool(parse_schema(copy.deepcopy(av))))
                    check('roundtrip_'+kind,m,lambda:cv.avro_to_iceberg(copy.deepcopy(av))==schema)
# Plain types provide a negative control for changes unrelated to named types.
for a in [True,False]:
    for b in [True,False]:
        s=Schema(field('a',1,StringType(),a),field('b',2,StringType(),b),schema_id=1)
        for m in [base,candidate]:
            c=m.AvroSchemaConversion(); av=c.iceberg_to_avro(s,'root')
            check('plain_control',m,lambda:c.avro_to_iceberg(copy.deepcopy(av))==s and bool(parse_schema(copy.deepcopy(av))))
for (g,m,k),v in sorted(counts.items()):
    if k=='total':print(g,m,counts[g,m,'ok'],v)
print('failure types',sorted(failures.items()))
```
