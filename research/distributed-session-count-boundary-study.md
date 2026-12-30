# Session counts across time partitions: ordered merge and late-event corrections

Independent synthetic data-engineering validation, 31 December 2026. This is a generic event-time study; no production event logs or external engine benchmark.

## Problem and exact merge

Events for one entity form a session when each adjacent time gap is at most g, including equality. Define a nonempty chronological chunk summary as (first time, last time, session count), with an empty summary as the identity. For non-overlapping time partitions A before B, their combined count is count(A)+count(B)-I(first(B)-last(A)<=g). The combined first and last timestamps are first(A) and last(B). This summary is associative for ordered, non-interleaved chunks because only consecutive boundary gaps matter. It is not a commutative aggregation over arbitrary overlapping or interleaved chunks, nor does it recover full session memberships. Simply summing partition-local counts overcounts sessions split at the boundary.

A newly arriving historical timestamp can also **decrease** the session count by bridging a previously disconnected gap. For sorted prior events, let its nearest predecessor and successor be l and r (allow missing). If both new gaps are <=g while r-l>g, two old sessions become one. If neither side is connected, it creates a new session; if just one side connects or the existing session already connects both, the count is unchanged. Duplicated timestamps have no effect.

## Experiment

90 synthetic traces, 30 per profile (dense, bursty, sparse), 50 entities each, 50 generated events before optional duplication or whole-entity absence. Integer event times, 237,897 total observed events, including duplicates. Three gap thresholds (0,5,20) and three time partition widths (10,30,100) give 810 trace/layout configurations and 40,500 per-entity comparisons. Every trace is paired across thresholds and partition widths.

Compare direct global sorting and gap counting, an independent union-of-intervals count over [t,t+g], a left-folded ordered summary merge, an ordered balanced merge tree, and naive partition-local count summation. Interval endpoints use **closed** coverage for the inclusive gap convention; other systems may choose a strict inequality. Test late-event correction on 13,500 random entity/threshold insertions and exhaustively enumerate presence patterns over eight integer times.

## Results

| Pattern | Gap | Partition width | Global count | Naive sum | Excess % | Wrong entity counts |
|---|---:|---:|---:|---:|---:|---:|
| dense | 0 | 10 | 61,561 | 61,561 | 0.0 | 0/1500 |
| dense | 0 | 30 | 61,561 | 61,561 | 0.0 | 0/1500 |
| dense | 0 | 100 | 61,561 | 61,561 | 0.0 | 0/1500 |
| dense | 5 | 10 | 18,649 | 31,467 | 68.7 | 1404/1500 |
| dense | 5 | 30 | 18,649 | 22,979 | 23.2 | 1382/1500 |
| dense | 5 | 100 | 18,649 | 19,583 | 5.0 | 840/1500 |
| dense | 20 | 10 | 1,404 | 25,523 | 1717.9 | 1404/1500 |
| dense | 20 | 30 | 1,404 | 9,461 | 573.9 | 1404/1500 |
| dense | 20 | 100 | 1,404 | 3,212 | 128.8 | 1404/1500 |
| bursty | 0 | 10 | 56,502 | 56,502 | 0.0 | 0/1500 |
| bursty | 0 | 30 | 56,502 | 56,502 | 0.0 | 0/1500 |
| bursty | 0 | 100 | 56,502 | 56,502 | 0.0 | 0/1500 |
| bursty | 5 | 10 | 14,007 | 22,548 | 61.0 | 1417/1500 |
| bursty | 5 | 30 | 14,007 | 16,865 | 20.4 | 1326/1500 |
| bursty | 5 | 100 | 14,007 | 14,758 | 5.4 | 622/1500 |
| bursty | 20 | 10 | 13,748 | 22,548 | 64.0 | 1417/1500 |
| bursty | 20 | 30 | 13,748 | 16,785 | 22.1 | 1347/1500 |
| bursty | 20 | 100 | 13,748 | 14,557 | 5.9 | 663/1500 |
| sparse | 0 | 10 | 69,599 | 69,599 | 0.0 | 0/1500 |
| sparse | 0 | 30 | 69,599 | 69,599 | 0.0 | 0/1500 |
| sparse | 0 | 100 | 69,599 | 69,599 | 0.0 | 0/1500 |
| sparse | 5 | 10 | 60,769 | 63,420 | 4.4 | 1237/1500 |
| sparse | 5 | 30 | 60,769 | 61,628 | 1.4 | 648/1500 |
| sparse | 5 | 100 | 60,769 | 61,033 | 0.4 | 241/1500 |
| sparse | 20 | 10 | 34,737 | 61,669 | 77.5 | 1427/1500 |
| sparse | 20 | 30 | 34,737 | 46,879 | 35.0 | 1427/1500 |
| sparse | 20 | 100 | 34,737 | 38,327 | 10.3 | 1362/1500 |

In the dense gap-20, width-10 case, naive partition summation reports 25,523 sessions versus the exact 1,404. Every nonempty entity is affected. Even the sparse gap-5 case retains some boundary error. Both ordered merge shapes and interval-union counts match sorted ground truth in all 40,500 entity comparisons. This is a count-only optimization; retaining full individual sessions would require additional state.

The 13,500 late timestamp trials show 920 reductions in count, 6528 increases, and 6052 unchanged counts. A simple counterexample is [0,10] with gap 5: two sessions; adding event time 5 merges them into one. Append-only reporting would miss that correction.

## Validation and limitations

200,079 successful assertions per execution; two identical deterministic ECMAScript V8 runs. 4,096 exhaustive pattern/gap/partition checks and 8,192 exhaustive late-time delta checks, plus direct sorted and interval controls, equality of ordered reduction trees, and an explicit rejection of overlapping/interleaved summary inputs. The toy merge checks per-entity chronology but production systems must enforce partition coverage, versioning, deduplication and correct watermark/late-data policy. This does not benchmark a database or streaming system, and does not address dynamic per-event gaps, arbitrary session labels, time zones or concurrent updates.

When time windows and session semantics are used in reports, communicate the exact boundary rule, do not add local session counts unless boundaries cannot join, and account for late events. Reference: [Google BigQuery range sessionization, MEETS versus OVERLAPS](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/range-functions#range_sessionize); [Apache Beam model, session windows](https://beam.apache.org/documentation/basics/). These are examples of production session-window semantics; neither was executed here.

## Reproduction

```javascript
function study(){
let seed=744419,checks=0;
const u=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return (seed>>>0)/4294967296};
function ck(c){if(!c)throw Error("assert "+checks);checks++}
function sorted(a){return a.slice().sort((x,y)=>x-y)}
function direct(a,g){let s=sorted(a),n=s.length?1:0;for(let i=1;i<s.length;i++)n+=s[i]-s[i-1]>g;return n}
function summary(a,g){if(!a.length)return null;let s=sorted(a);return {first:s[0],last:s[s.length-1],count:direct(s,g)}}
function merge(a,b,g){if(!a)return b;if(!b)return a;if(a.last>b.first)throw Error("out-of-order summaries");return {first:a.first,last:b.last,count:a.count+b.count-(b.first-a.last<=g?1:0)}}
function reduceTree(a,g){if(a.length===0)return null;if(a.length===1)return a[0];let m=Math.floor(a.length/2);return merge(reduceTree(a.slice(0,m),g),reduceTree(a.slice(m),g),g)}
function interval(a,g){let s=sorted(a),right=-Infinity,count=0;for(let t of s){if(t>right)count++;right=Math.max(right,t+g)}return count}
function partition(a,g,w){let chunks=new Map();for(let t of a){let i=Math.floor(t/w);if(!chunks.has(i))chunks.set(i,[]);chunks.get(i).push(t)}let list=[...chunks].sort((a,b)=>a[0]-b[0]).map(x=>summary(x[1],g));let left=list.reduce((acc,x)=>merge(acc,x,g),null),tree=reduceTree(list,g),oracle=direct(a,g),raw=list.reduce((s,x)=>s+x.count,0);
 ck((left?.count??0)===oracle);ck(JSON.stringify(left)===JSON.stringify(tree));ck(interval(a,g)===oracle);ck(raw>=oracle);
 return {oracle,raw,chunks:list.length}
}
function lateDelta(a,t,g){
 let left=-Infinity,right=Infinity;for(let x of a){if(x<=t)left=Math.max(left,x);if(x>=t)right=Math.min(right,x)}
 let l=t-left<=g,r=right-t<=g;
 return l&&r?(right-left>g?-1:0):l||r?0:1
}
let stats={},late={n:0,decrease:0,increase:0,unchanged:0},events=0,fixture=0,exhaustive=0;
for(let pattern of ["dense","bursty","sparse"])for(let rep=0;rep<30;rep++){
 let keys=Array.from({length:50},()=>{let a=[],t=Math.floor(u()*30);for(let j=0;j<50;j++){t+=pattern==="dense"?Math.floor(u()*8):pattern==="sparse"?Math.floor(u()*40):u()<.82?Math.floor(u()*4):20+Math.floor(u()*50);a.push(t);if(u()<.12)a.push(t)}if(u()<.05)return [];return a});
 events+=keys.reduce((s,x)=>s+x.length,0);
 for(let g of [0,5,20])for(let w of [10,30,100]){
  let key=pattern+"|"+g+"|"+w,o=stats[key]??={keys:0,wrong:0,oracle:0,raw:0,chunks:0};
  for(let a of keys){let x=partition(a,g,w);o.keys++;o.wrong+=x.raw!==x.oracle;o.oracle+=x.oracle;o.raw+=x.raw;o.chunks+=x.chunks}fixture++;
 }
 for(let g of [0,5,20])for(let a of keys){let t=Math.floor(u()*Math.max(1,...a)),pred=lateDelta(a,t,g),actual=direct(a.concat([t]),g)-direct(a,g);ck(pred===actual);late.n++;late.decrease+=actual===-1;late.increase+=actual===1;late.unchanged+=actual===0}
}
for(let m=0;m<256;m++){let a=Array.from({length:8},(_,j)=>j).filter(j=>m>>j&1);for(let g of [0,1,2,3])for(let w of [1,2,3,5]){partition(a,g,w);exhaustive++}for(let g of [0,1,2,3])for(let t=0;t<8;t++)ck(lateDelta(a,t,g)===direct(a.concat([t]),g)-direct(a,g))}
ck(direct([0,10],5)===2);ck(direct([0,5,10],5)===1);let threw=false;try{merge(summary([0,9],5),summary([3,12],5),5)}catch(e){threw=true}ck(threw);
return {checks,events,fixture,exhaustive,late,stats}
}
const first=study(),second=study();
if(JSON.stringify(first)!==JSON.stringify(second))throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
```
