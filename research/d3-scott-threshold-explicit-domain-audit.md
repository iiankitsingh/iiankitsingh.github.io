# D3-array Scott threshold: independent review of explicit-domain scale behavior

Independent source-pinned review, 31 December 2026. [Issue #316](https://github.com/d3/d3-array/issues/316) and [PR #317](https://github.com/d3/d3-array/pull/317) are existing work by other contributors. This note reports local test evidence only, not a duplicate PR, upstream merge, or co-authorship.

## Findings

Compared upstream [24c015e](https://github.com/d3/d3-array/commit/24c015e4d894ee44af6cf6a2cc9e300b1885b0d9) and candidate [e250cbd](https://github.com/d3/d3-array/pull/317/commits/e250cbd3634be49f6e52dadcf766c9fff88ab5d8). The pinned source routines for count, variance, deviation and thresholdScott were inspected and evaluated in V8 with import/export wiring adapted only for the sandbox. Candidate thresholdScott scales by the supplied domain endpoints; the default extent domain tracks the values' scale, but explicit domains do not have to do so. The source of bin passes the values and the chosen domain to the threshold function before filtering events into bins.

I verified the proposed default-extent fix, and found an additional explicit-domain edge case. For values [1,2,3,4] and explicit domain [0, 2**-700], baseline thresholdScott returns 1 (correct), whereas the candidate returns 0. If the explicit upper endpoint is 2**700, baseline returns about 1.8532492233649802e210 and the candidate 1. The oversized-count example is only a scalar calculation; a count that large is not a practical histogram. No histogram allocation or plotting was attempted.

## Evaluation

120 nonconstant small-integer arrays, five sizes (4,8,16,32,64), 24 seeded fixtures per size. Scale values by powers of two with exponents -1000,-700,-350,0,350,700,1000. Evaluate the default extent domain and separately supplied positive domains [0,2**b] across the same exponents. For the reference, derive sample variance from exact small-integer sums and squared sums on the unscaled data. Thus the standard deviation is computed before any potentially overflowing or underflowing squares. Calculate the ideal Scott ratio in terms of powers of two; omit cases where the reference ratio overflows, and ceil positive ratios to at least one. Matching criterion: exact count when reference <1e12; relative error <1e-12 for larger finite counts where binary64 spacing exceeds integer resolution.

| Domain regime | Queries | Baseline matches | Candidate matches | Corrected cases | Newly mismatched cases |
|---|---:|---:|---:|---:|---:|
| extent | 840 | 382 | 840 | 458 | 0 |
| explicit:matched | 840 | 600 | 840 | 240 | 0 |
| explicit:wide | 1560 | 840 | 720 | 360 | 480 |
| explicit:narrow | 2520 | 1080 | 1680 | 1080 | 480 |

The candidate matched all 840 tested extent queries, a clear improvement. It also corrected all matched-scale explicit queries. With independently scaled explicit domains it introduced 960 mismatches that had matched baseline (480 wide, 480 narrow), although it also corrected some previously failing cases. This additional boundary should be considered separately from the successful default-extent correction. A useful next step for a contributor who is reviewing the PR would be to test explicit domain scales using an independently scaled deviation and range, with careful handling of positive ratios approaching zero and count-overflow policies. No implementation of that follow-up is claimed here.

## Reproduction and limits

5,760 threshold comparisons, 360 unit-scale assertions and two identical executions. The comparison uses actual retrieved functions, not a reimplementation of either proposed formula. No full repository test suite run, no browser chart or huge bin generation, and no production impact claim. The following independent harness expects imports from two local pinned checkouts.

```javascript
// Adjust the two checkout locations to the stated commits.
import thresholdScott from "./base/src/threshold/scott.js";
import candidate from "./candidate/src/threshold/scott.js";
function study(){
 let seed=970521,checks=0,fixtures=0,queries=0,stats={},examples=[];
 const u=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return (seed>>>0)/4294967296};
 const ck=c=>{if(!c)throw Error("check "+checks);checks++};
 const good=(v,ref)=>Number.isFinite(v)&&(ref<1e12?v===ref:Math.abs(v/ref-1)<1e-12);
 for(let n of [4,8,16,32,64])for(let rep=0;rep<24;rep++){
  const unit=Array.from({length:n},()=>Math.floor(u()*31)-15);if(unit.every(x=>x===unit[0]))unit[n-1]++;
  const sx=unit.reduce((s,x)=>s+x,0),sq=unit.reduce((s,x)=>s+x*x,0),dev=Math.sqrt((n*sq-sx*sx)/(n*(n-1)));
  ck(dev>0);let min=Math.min(...unit),max=Math.max(...unit),baseRef=Math.ceil((max-min)*Math.cbrt(n)/(3.49*dev));
  ck(good(thresholdScott(unit,min,max),baseRef));ck(good(candidate(unit,min,max),baseRef));fixtures++;
  for(let a of [-1000,-700,-350,0,350,700,1000]){
   let data=unit.map(x=>x*2**a);if(!data.every(Number.isFinite))continue;
   for(let b of [-1000,-700,-350,0,350,700,1000]){
    for(let domain of ["extent","explicit"]){
     if(domain==="extent"&&b!==a)continue;
     let lo=domain==="extent"?min*2**a:0,hi=domain==="extent"?max*2**a:2**b;
     let ratio=domain==="extent"?(max-min)*Math.cbrt(n)/(3.49*dev):(Math.cbrt(n)/(3.49*dev))*2**(b-a);
     if(ratio===Infinity)continue;
     let ref=Math.max(1,Math.ceil(ratio)); // positive ratio may underflow to 0
     let x=thresholdScott(data,lo,hi),y=candidate(data,lo,hi),key=domain+(domain==="explicit"?(b-a>0?":wide":b-a<0?":narrow":":matched"):"");
     let o=stats[key]??={n:0,baseOK:0,prOK:0,regression:0,improve:0};
     let baseOK=good(x,ref),prOK=good(y,ref);o.n++;o.baseOK+=baseOK;o.prOK+=prOK;o.regression+=baseOK&&!prOK;o.improve+=!baseOK&&prOK;queries++;
     if(baseOK&&!prOK&&examples.length<8)examples.push({n,a,b,domain,ref,base:x,pr:y});
    }
   }
  }
 }
 const example=[1,2,3,4],lo=0,hi=2**700;
 let ref=Math.ceil(hi*Math.cbrt(4)/(3.49*Math.sqrt(5/3)));return {checks,fixtures,queries,stats,examples,explicitControl:{ref,base:thresholdScott(example,lo,hi),pr:candidate(example,lo,hi)}};
}

const first=study(),second=study();
if(JSON.stringify(first)!==JSON.stringify(second))throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
console.log([2**-700,2**700].map(hi=>({
  hi,base:thresholdScott([1,2,3,4],0,hi),
  candidate:candidate([1,2,3,4],0,hi),
  reference:Math.max(1, Math.ceil(hi*Math.cbrt(4)/(3.49*Math.sqrt(5/3))))
})));
```

Sources: [D3 binning and domain documentation](https://d3js.org/d3-array/bin); [baseline bin source](https://github.com/d3/d3-array/blob/24c015e4d894ee44af6cf6a2cc9e300b1885b0d9/src/bin.js); [candidate threshold diff](https://github.com/d3/d3-array/pull/317/files).
