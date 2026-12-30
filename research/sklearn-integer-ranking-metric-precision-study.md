# scikit-learn ranking metrics at integer precision boundaries

**Independent validation, December 31, 2026.** The unsigned-score issue was previously reported by another researcher in [scikit-learn #35738](https://github.com/scikit-learn/scikit-learn/issues/35738), and the proposed [PR #35801](https://github.com/scikit-learn/scikit-learn/pull/35801) was closed before issue consensus. The issue explicitly says it is not ready for a PR. This note is a reproducible independent extension, not an upstream submission, solicitation, or claim of code ownership.

## Question

Casting unsigned scores to float64 appears to avoid modular negation for small integers, but can also collapse distinct 64-bit integers into a false tie. Can a lossless ordinal mapping preserve ranking and tie semantics without interpreting integer magnitude as probability?

Test the actual scikit-learn public APIs dcg_score, ndcg_score (default tie averaging), and label_ranking_average_precision_score (LRAP), on synthetic nontrivial binary relevance vectors. Exact integer comparisons, not floating-point converted scores, define the ranking oracle.

## Environment and method

Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, cloud CPU. The installed source inspection confirms unsigned negation in the tie-averaged DCG helper and LRAP. Other DCG paths can differ. Reproduce the original two-label case: y_true=[0,1], uint8 scores [0,1] returns DCG@1=0 and LRAP=0.5; float64 gives both 1.0.

The independent oracle groups equal integer scores, sorts groups descending, averages true gains within ties, computes discounts and ideal gains, and calculates LRAP directly from counts of relevant and total labels at equal or higher score. Python integers preserve exact comparisons. The ordinal transformation maps each distinct score within one row to an increasing small code and preserves equality exactly. The same rank-only public metric APIs are then called with the code vector. The transformation does not alter ground truth or claim to repair upstream.

960 fixtures across five integer dtypes, four score regimes, three label counts (2,8,16), and sixteen seeded replicates. Metrics at k=1, k=min(n,3), and k=n (unique k values), plus LRAP. Total 18,240 real metric evaluations across raw, float64 cast, and ordinal input; 112,640 checks per run covering oracle permutation invariance, exact integer roundtrip, pairwise code order/equality, and ordinal metric agreement. Two independent runs returned identical JSON.

## Results

| dtype / regime | Fixtures | Float64 false ties (fixtures) | Raw metric matches | Float64 matches | Ordinal matches |
|---|---:|---:|---:|---:|---:|
| int64/extreme-adjacent | 48 | 48 | 28/304 | 8/304 | 304/304 |
| int64/full-range | 48 | 0 | 304/304 | 304/304 | 304/304 |
| int64/precision-boundary | 48 | 48 | 304/304 | 111/304 | 304/304 |
| int64/zero-small | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint16/extreme-adjacent | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint16/full-range | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint16/precision-boundary | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint16/zero-small | 48 | 0 | 12/304 | 304/304 | 304/304 |
| uint32/extreme-adjacent | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint32/full-range | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint32/precision-boundary | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint32/zero-small | 48 | 0 | 12/304 | 304/304 | 304/304 |
| uint64/extreme-adjacent | 48 | 48 | 304/304 | 10/304 | 304/304 |
| uint64/full-range | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint64/precision-boundary | 48 | 48 | 304/304 | 127/304 | 304/304 |
| uint64/zero-small | 48 | 0 | 19/304 | 304/304 | 304/304 |
| uint8/extreme-adjacent | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint8/full-range | 48 | 0 | 283/304 | 304/304 | 304/304 |
| uint8/precision-boundary | 48 | 0 | 304/304 | 304/304 | 304/304 |
| uint8/zero-small | 48 | 0 | 12/304 | 304/304 | 304/304 |
| Total | 960 | 192 | 4622/6080 | 5120/6080 | 6080/6080 |

The direct integer path mismatched 1458 outputs, mainly in the zero-containing unsigned sets and near the signed int64 minimum. Float64 fixed those small unsigned cases and introduced no loss in the sampled uint8/16/32 fixtures, but mismatched 960 outputs across 192 signed/unsigned 64-bit adjacent-boundary fixtures. All 6080 ordinal results matched.

For the exact uint64 scores [18446744073709551599,18446744073709551600] and y_true=[0,1], distinct values become equal after a float64 cast. DCG@1 and NDCG@1 incorrectly appear 0.5 rather than 1 under this conversion; ordinal coding preserves the higher score. The signed int64 minimum is another separate edge: negating it in the same signed dtype overflows.

## Interpretation and limits

For **rank-only** metrics, a tie-preserving ordinal mapping within a query can avoid these two representation failures on the tested version. It is not suitable for probability calibration, log loss, cross-query thresholding, or any score-magnitude-sensitive metric. The experiment uses binary labels and default tie semantics, not arbitrary graded gains, sparse labels, sample weights, ignore_ties=True or alternative array backends. A correct upstream implementation should preserve original order and equality directly, not necessarily introduce the extra ordinal mapping allocation. The upstream issue is awaiting consensus; do not open a duplicate PR.

Source references: [DCG documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.dcg_score.html), [LRAP documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.label_ranking_average_precision_score.html), and linked original issue. Documentation describes rank/tie semantics; only installed version 1.8.0 was executed, not latest main.

## Replay

Save as rank-metrics-review.py, install scikit-learn 1.8.0 and NumPy 2.3.5 in an isolated environment, and run twice to compare JSON outputs. No external dataset is required.

```python
import sys, json, random, math, warnings
from collections import defaultdict
import sklearn
import numpy as np
from sklearn.metrics import dcg_score, ndcg_score, label_ranking_average_precision_score as lrap

def dcg_oracle(y,s,k):
    groups=defaultdict(list)
    for label,score in zip(y,s): groups[int(score)].append(int(label))
    pos=0; result=0.
    for score,labels in sorted(groups.items(),reverse=True):
        gain=sum(labels)/len(labels)
        for j in range(pos,min(pos+len(labels),k)):
            result+=gain/math.log2(j+2)
        pos+=len(labels)
    return result

def oracle(y,s,ks):
    result={}
    for k in ks:
        d=dcg_oracle(y,s,k); ideal=dcg_oracle(y,y,k)
        result[f"dcg@{k}"]=d
        result[f"ndcg@{k}"]=d/ideal
    relevant=[i for i,x in enumerate(y) if x]
    result["lrap"]=sum(sum(y[j] for j in range(len(y)) if s[j]>=s[i])/
                       sum(sj>=s[i] for sj in s) for i in relevant)/len(relevant)
    return result

def native(y,s,ks):
    result={}
    y=np.array([y]); s=np.array([s])
    for k in ks:
        result[f"dcg@{k}"]=float(dcg_score(y,s,k=k))
        result[f"ndcg@{k}"]=float(ndcg_score(y,s,k=k))
    result["lrap"]=float(lrap(y,s))
    return result

def run():
    rng=random.Random(231287); stats=defaultdict(lambda:defaultdict(int))
    checks=0;test_cases=0;metrics=0;examples=[]
    def check(x):
        nonlocal checks
        checks+=1; assert x
    for dtype in (np.uint8,np.uint16,np.uint32,np.uint64,np.int64):
      lim=np.iinfo(dtype)
      for n in (2,8,16):
        ks=sorted(set([1,min(n,3),n]))
        for mode in ("zero-small","full-range","extreme-adjacent","precision-boundary"):
          for rep in range(16):
            if mode=="zero-small":
                s=[rng.randrange(0,5) for _ in range(n)];s[0]=0;s[1]=1
            elif mode=="full-range":
                s=[rng.randrange(int(lim.min),int(lim.max)+1) for _ in range(n)]
            elif mode=="extreme-adjacent":
                edge=int(lim.min) if dtype==np.int64 else int(lim.max)-16
                s=[edge+rng.randrange(16) for _ in range(n)];s[0]=edge;s[1]=edge+1
            else:
                edge=min(2**53,int(lim.max)//2)
                s=[edge+rng.randrange(8) for _ in range(n)];s[0]=edge;s[1]=edge+1
            y=[rng.randrange(2) for _ in range(n)]
            if all(a==y[0] for a in y): y[-1]=1-y[0]
            ref=oracle(y,s,ks)
            p=list(range(n));rng.shuffle(p)
            ref_shuffled=oracle([y[i] for i in p],[s[i] for i in p],ks)
            check(all(abs(v-ref_shuffled[k])<1e-12 for k,v in ref.items()))
            codes={v:i for i,v in enumerate(sorted(set(s)))}
            coded=np.array([codes[v] for v in s],dtype=np.float64)
            check(len(set(coded.tolist()))==len(set(s)))
            for i in range(n):
                for j in range(n):
                    check((s[i]<s[j])==(coded[i]<coded[j]) and (s[i]==s[j])==(coded[i]==coded[j]))
            exact=np.array(s,dtype=dtype)
            check(exact.tolist()==s)
            f64=exact.astype(np.float64)
            group=f"{dtype.__name__}/{mode}";d=stats[group];d["fixtures"]+=1
            d["float_collisions"]+=int(len(set(f64.tolist()))<len(set(s)))
            test_cases+=1
            for name,values in [("raw",exact),("float64",f64),("ordinal",coded)]:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    actual=native(y,values,ks)
                for k,v in actual.items():
                    ok=math.isclose(v,ref[k],rel_tol=1e-12,abs_tol=1e-12)
                    d[name+"_total"]+=1; d[name+"_matched"]+=int(ok)
                    d[name+"_"+k.split("@")[0]+"_mismatch"]+=int(not ok)
                    metrics+=1
                    if name=="ordinal": check(ok)
                    if not ok and name=="float64" and len(examples)<3:
                        examples.append({"dtype":dtype.__name__,"mode":mode,"metric":k,"y":y,"s":s,"actual":v,"reference":ref[k]})
    return {"python":sys.version.split()[0],"numpy":np.__version__,"sklearn":sklearn.__version__,
            "fixtures":test_cases,"metric_evaluations":metrics,"checks":checks,
            "groups":{k:dict(v) for k,v in stats.items()},"examples":examples}
if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,indent=2))

```
