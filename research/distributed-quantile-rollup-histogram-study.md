# Distributed percentiles: why partition quantiles cannot simply be rolled up

Independent synthetic reproducibility study, 30 December 2026. This is a data-engineering note, not a bug report or benchmark of an existing quantile implementation.

## Question

Can a dashboard roll up per-shard p50, p90 and p99 by weighting them by shard size? Unlike counts and sums, individual quantiles do not describe how observations are distributed inside the shard. In the bounded integer case, a simple count histogram is a mergeable alternative that provides an exact quantile **interval**.

### Exact counterexample

Using nearest-rank quantiles (sorted index ceil(p*n)-1), two shards of three records each have medians 0 and 1 in both datasets:
- A: [0,0,0] and [1,1,1]; pooled median = 0.
- B: [0,0,100] and [1,1,1]; pooled median = 1.

The local median/count summaries are identical. No function of just those summaries can distinguish these pooled medians.

## Experiment

240 independent seeded synthetic datasets of 2,048 integer observations in [0,4095], 60 each for uniform, bimodal, discrete/tied and clipped heavy-tail distributions. Each is reused across three shard layouts: original independent generation order, balanced sorted ranges, and unequal sorted ranges (128, 256, 512, 1,152). This gives 720 paired layout configurations and 2,160 quantile queries. The ground truth is pooled sorting and nearest rank, verified by counting values strictly below and at or below the selected value. All experiments used ECMAScript binary64 Number arithmetic and deterministic xorshift32 in V8; no external package or production dataset. Two complete executions produced identical serialized results.

Comparators: size-weighted arithmetic mean of local quantiles; size-weighted median of local quantiles (lower median convention); merged common count histograms of widths 16, 64 and 256 (256, 64 and 16 bins respectively), reported as the midpoint of the containing interval. The rank error of a proposed value x is its distance to the empirical rank interval [count(v<x)/N, count(v<=x)/N], measured from target p. This respects ties; the midpoint is not necessarily observed. For integer bins, the true nearest-rank quantile lies in the selected bin [lo,hi], and its distance from the midpoint is at most (width-1)/2. This is a value bound, not a uniform rank bound.

## Results

Mean absolute errors across four distributions and three target percentiles per layout (720 queries per layout/method):

| Layout | Method | Mean rank error (percentage points) | Mean absolute value error | Rank error >5 pp |
|---|---|---:|---:|---:|
| random-balanced | weighted-mean-local | 0.182 | 6.329 | 0/720 |
| random-balanced | weighted-median-local | 0.328 | 9.842 | 0/720 |
| random-balanced | hist-16 | 3.622 | 4.503 | 179/720 |
| random-balanced | hist-64 | 5.506 | 19.183 | 273/720 |
| random-balanced | hist-256 | 8.754 | 82.468 | 359/720 |
| range-balanced | weighted-mean-local | 19.027 | 1370.409 | 562/720 |
| range-balanced | weighted-median-local | 32.857 | 1880.243 | 660/720 |
| range-balanced | hist-16 | 3.622 | 4.503 | 179/720 |
| range-balanced | hist-64 | 5.506 | 19.183 | 273/720 |
| range-balanced | hist-256 | 8.754 | 82.468 | 359/720 |
| range-skewed | weighted-mean-local | 15.274 | 1012.171 | 539/720 |
| range-skewed | weighted-median-local | 7.983 | 448.251 | 240/720 |
| range-skewed | hist-16 | 3.622 | 4.503 | 179/720 |
| range-skewed | hist-64 | 5.506 | 19.183 | 273/720 |
| range-skewed | hist-256 | 8.754 | 82.468 | 359/720 |

Selected slices (60 data sets each):

| Layout | Distribution | p | Method | Mean rank error (pp) | Mean abs value error | Max abs value error |
|---|---|---:|---|---:|---:|---:|
| random-balanced | uniform | 0.99 | weighted-mean-local | 0.184 | 6.763 | 21.500 |
| random-balanced | uniform | 0.99 | weighted-median-local | 0.242 | 11.400 | 39.000 |
| random-balanced | uniform | 0.99 | hist-16 | 0.137 | 4.067 | 7.500 |
| random-balanced | uniform | 0.99 | hist-64 | 0.243 | 10.517 | 31.500 |
| random-balanced | uniform | 0.99 | hist-256 | 2.140 | 86.167 | 102.500 |
| range-skewed | bimodal | 0.5 | weighted-mean-local | 14.852 | 1427.424 | 1436.375 |
| range-skewed | bimodal | 0.5 | weighted-median-local | 21.765 | 2605.117 | 2623.000 |
| range-skewed | bimodal | 0.5 | hist-16 | 0.841 | 2.617 | 7.500 |
| range-skewed | bimodal | 0.5 | hist-64 | 8.257 | 25.317 | 31.500 |
| range-skewed | bimodal | 0.5 | hist-256 | 22.750 | 70.383 | 77.500 |
| range-skewed | heavy-tail | 0.99 | weighted-mean-local | 2.356 | 1775.928 | 1776.500 |
| range-skewed | heavy-tail | 0.99 | weighted-median-local | 0.000 | 0.000 | 0.000 |
| range-skewed | heavy-tail | 0.99 | hist-16 | 1.248 | 7.500 | 7.500 |
| range-skewed | heavy-tail | 0.99 | hist-64 | 1.257 | 31.500 | 31.500 |
| range-skewed | heavy-tail | 0.99 | hist-256 | 1.299 | 127.500 | 127.500 |

Under the skewed range layout with bimodal observations, weighted averaging of shard medians missed pooled p50 by about 1,427 units on average; the 16-unit histogram midpoint missed by 2.62 units. The coarser midpoint may have large rank error even when its value bound is small. Conversely, the clipped heavy-tail p99 case sometimes makes a naïve summary exactly correct due to ties at the known bound. Such agreement is not proof of mergeability.

### Verification

505,440 successful assertions per run: 241,920 merged/direct bin checks, 241,920 reverse-order merge checks, 12,960 interval and midpoint bounds, 6,480 raw-count bin boundary checks, and 2,160 sorted-rank oracle checks. Zero failures across two matching runs. These are deterministic comparisons, not independent statistical observations.

## Practical implications and limitations

For fixed bounded integer domains, use agreed bin edges, retain counts and total, merge by addition, and return the bracketing interval instead of treating its midpoint as an exact percentile. Never double-count replayed shards. Histograms are unsuitable without a carefully chosen domain and overflow policy; wide bins can produce large rank uncertainty near concentrated values. Counts here stay below exact integer precision/Int32 limits; production pipelines must use larger safe count types. The study does not compare KLL, t-digest, REQ or commercial engines, and does not recommend replacing them. For unbounded/high-resolution streams, use an appropriate mergeable quantile sketch with documented rank guarantees.

References:
- [Apache DataSketches quantiles overview](https://datasketches.apache.org/docs/QuantilesAll/QuantilesOverview.html): distinctions between rank and value errors.
- [Apache DataSketches KLL accuracy and size](https://datasketches.apache.org/docs/KLL/KLLAccuracyAndSize.html): rank-error guarantees of that implementation.
- [Google BigQuery KLL functions](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/kll_functions): supported sketch initialization, merging and extraction.

## Reproduction

Run the following in a modern JavaScript runtime. The full result object contains each distribution/layout/quantile/method cell, including counts, sums, maximum errors and counts exceeding 5 percentage points. The exact study run executed this function twice and compared serialized outputs.

```javascript
function study(){
let s=123456789;
const rnd=()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)/4294967296};
const sorted=a=>a.slice().sort((a,b)=>a-b);
const rank=(p,n)=>Math.ceil(p*n)-1;
const q=(a,p)=>sorted(a)[rank(p,a.length)];
const N=2048,B=[16,64,256],P=[.5,.9,.99],stats={},checks={histogram:0,interval:0,rank:0,reverse:0,oracle:0};let cases=0;
function ok(c,k){if(!c)throw Error(k);checks[k]++}
function hist(a,w){let h=new Int32Array(4096/w);for(const x of a)h[Math.floor(x/w)]++;return h}
function bracket(h,p,n,w){let c=0;for(let i=0;i<h.length;i++){c+=h[i];if(c>rank(p,n))return [i*w,(i+1)*w-1]}throw Error("missing")}
function accumulate(key,err,ve){let o=stats[key]??={count:0,rankSum:0,rankMax:0,valueSum:0,valueMax:0,rankOver05:0};o.count++;o.rankSum+=err;o.rankMax=Math.max(o.rankMax,err);o.valueSum+=ve;o.valueMax=Math.max(o.valueMax,ve);o.rankOver05+=err>.05}
function rankError(a,x,p){let below=0,le=0;for(let v of a){below+=v<x;le+=v<=x}return Math.max(0,below/a.length-p,p-le/a.length)}
for(let rep=0;rep<60;rep++)for(let dist of ["uniform","bimodal","discrete","heavy-tail"]){
 let a=Array.from({length:N},()=>{let u=rnd();return dist==="uniform"?Math.floor(u*4096):dist==="bimodal"?Math.floor(u<.65?300+rnd()*200:3000+rnd()*300):dist==="discrete"?[0,10,40,100,1000,4095][Math.floor(u*6)]:Math.min(4095,Math.floor(20/(1-u)**1.4))});
 let ordered=sorted(a);
 for(let layout of ["random-balanced","range-balanced","range-skewed"]){
 let seq=layout==="random-balanced"?a:ordered,counts=layout==="range-skewed"?[128,256,512,1152]:[512,512,512,512],pos=0;
 let parts=counts.map(n=>{let x=seq.slice(pos,pos+n);pos+=n;return x});
 cases++;
 let hists=B.map(w=>{let h=parts.map(a=>hist(a,w)), merged=h[0].map((_,i)=>h.reduce((v,x)=>v+x[i],0)),reverse=h[0].map((_,i)=>h.slice().reverse().reduce((v,x)=>v+x[i],0)), direct=hist(a,w); for(let i=0;i<merged.length;i++){ok(merged[i]===direct[i],"histogram");ok(merged[i]===reverse[i],"reverse")}return merged});
 for(let p of P){
 let exact=ordered[rank(p,N)], oracle=a.filter(x=>x<exact).length<rank(p,N)+1&&a.filter(x=>x<=exact).length>=rank(p,N)+1;ok(oracle,"oracle");
 let local=parts.map(x=>({v:q(x,p),n:x.length}));
 let mean=local.reduce((v,x)=>v+x.n*x.v,0)/N;let cum=0,med;for(let x of local.slice().sort((a,b)=>a.v-b.v)){cum+=x.n;if(cum>=N/2){med=x.v;break}}
 for(let [method,v] of [["weighted-mean-local",mean],["weighted-median-local",med]])accumulate([layout,dist,p,method].join("|"),rankError(a,v,p),Math.abs(v-exact));
 for(let i=0;i<B.length;i++){let w=B[i],h=hists[i], [lo,hi]=bracket(h,p,N,w),mid=(lo+hi)/2;
 ok(lo<=exact&&exact<=hi,"interval");
 ok(Math.abs(mid-exact)<=(w-1)/2,"interval");
 let below=a.filter(x=>x<lo).length,through=a.filter(x=>x<=hi).length;
 ok(below<=rank(p,N)&&through>rank(p,N),"rank");
 accumulate([layout,dist,p,"hist-"+w].join("|"),rankError(a,mid,p),Math.abs(mid-exact));
 }
 }
 }
}
return {cases,checks,stats};
}
const first=study(), second=study();
if(JSON.stringify(first)!==JSON.stringify(second)) throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
```
