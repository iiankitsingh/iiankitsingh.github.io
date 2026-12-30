# Rolling distinct counts: exact expiry and overlapping user-days

Independent synthetic data-engineering validation, 31 December 2026. No customer identifiers, production datasets or library-specific bug claims.

## Problem

Counting unique entities over a rolling calendar window is not equivalent to summing daily distinct counts. Maintaining a single active set and deleting each ID when its oldest day expires is also wrong if the same ID occurred on a newer day. An exact streaming solution keeps a count of active **days** for each ID, rather than only its presence. An independent batch solution builds the union of each ID's covered query-day intervals.

For query day t and window w, an event on day d belongs precisely when t-w+1 <= d <= t. Therefore that event contributes membership for query days [d,d+w-1]. Merging overlapping or adjacent coverage intervals per ID, then sweeping start/end+1 count changes, counts each ID at most once on each day.

## Experiment

150 seeded independent synthetic 90-day event streams: 50 each for returning-heavy (90% draws from 100 recurring IDs), mixed (50%), and mostly-new (5%); other IDs are unique by day and slot. For each day independently, 12% chance of entirely missing activity, otherwise 80 draws with 25% duplicate event insertion and 8% null insertion. Nulls do not represent identities. Cross each stream with four calendar windows (1,7,30,60 days) using the same stream for every window, yielding 600 configurations/54,000 day-window queries.

Compare:
1. Rebuild a distinct set from the raw events in each window (oracle).
2. Sum distinct daily counts (incorrect with cross-day duplicates).
3. Single active set: delete IDs from expiring day, then insert current day (incorrect when an expiring ID reappears on an intermediate day).
4. Maintain positive day-reference counts in a map (exact).
5. Offline per-ID interval union with a difference-array sweep (exact).

Measure relative aggregate count error (sum of errors divided by sum of oracle counts), number of incorrect queries, and nominal counting work. Reference-count updates count processed distinct entering/expiring ID-days; oracle scans count raw events revisited, including duplicates and nulls. These are operation tallies, not direct wall-clock or memory benchmarks.

## Results

| Stream | Days | Daily sum wrong | Aggregate excess % | Set expiry wrong | Aggregate shortfall % | Refcount updates | Oracle row visits |
|---|---:|---:|---:|---:|---:|---:|---:|
| returning | 1 | 0/4500 | 0.00 | 0/4500 | 0.00 | 471,887 | 424,242 |
| returning | 7 | 4436/4500 | 145.48 | 4140/4500 | 21.40 | 456,057 | 2,870,560 |
| returning | 30 | 4436/4500 | 378.61 | 2990/4500 | 8.36 | 394,323 | 10,650,057 |
| returning | 60 | 4436/4500 | 452.86 | 1490/4500 | 2.96 | 315,911 | 17,040,031 |
| mixed | 1 | 0/4500 | 0.00 | 0/4500 | 0.00 | 574,716 | 421,038 |
| mixed | 7 | 4441/4500 | 32.75 | 4143/4500 | 9.23 | 555,314 | 2,846,410 |
| mixed | 30 | 4441/4500 | 64.36 | 2993/4500 | 2.78 | 482,552 | 10,596,445 |
| mixed | 60 | 4441/4500 | 70.75 | 1493/4500 | 0.88 | 386,163 | 17,052,230 |
| mostly-new | 1 | 0/4500 | 0.00 | 0/4500 | 0.00 | 630,047 | 422,522 |
| mostly-new | 7 | 3755/4500 | 0.48 | 3529/4500 | 0.39 | 608,788 | 2,853,287 |
| mostly-new | 30 | 4305/4500 | 1.75 | 2987/4500 | 0.69 | 527,022 | 10,597,772 |
| mostly-new | 60 | 4305/4500 | 2.56 | 1490/4500 | 0.30 | 424,552 | 17,017,694 |

For the returning-heavy 30-day case, daily distinct summation overstates aggregate counts by 378.61% and is wrong on 4,436/4,500 queries. Single-set expiry undercounts aggregate counts by 8.36% and is wrong on 2,990/4,500. Reference counts and interval union match the oracle on every query in all configurations. Refcounts perform 394,323 ID-day changes versus 10,650,057 raw row visits for the rebuild in this particular fixture; preprocessing daily sets, hash-table work and sorting/storage costs are not included in that comparison.

## Controls

Exhaust all 4,096 possible presence/absence patterns for three IDs on four days, with widths 1–4: 16,384 fixtures and 65,536 query results. Combined with the larger synthetic grids this gives 119,536 comparisons of query results and 3,088,476 successful assertions (including positive counter checks, exact membership, matching reference and interval counts, and directional inequalities for the incorrect approximations). Two complete ECMAScript V8 executions returned identical serialized output.

Boundary behavior: width 1 reduces to daily distinct counts; empty days age out earlier events even when no records arrive; null/duplicate inputs do not increment an ID's day count more than once. First days use only available history (no invented prehistory). Query days are integer calendar days, not row counts or sub-day timestamps.

## Deployment considerations

Use calendars and event-time boundaries explicitly, and handle late-arriving events or corrections by replaying affected windows or revising maintained state. For bounded exact windows, reference-count changes depend on daily distinct IDs; interval union can be useful for historical batch replay but requires retaining events or per-ID days. Neither implementation here is a production distributed engine, and neither establishes real-world performance. Use mergeable sketches when approximate union is acceptable, with an expiry strategy appropriate for the specific sketch; an ordinary HLL count is not subtractable by removing expired ID counts. This study does not benchmark HLL or any cloud service.

References: [Google BigQuery sketch overview](https://docs.cloud.google.com/bigquery/docs/sketches) and [Apache DataSketches major sketch families](https://datasketches.apache.org/docs/Architecture/MajorSketchFamilies.html).

## Reproduction

```javascript
function study(){
let seed=475913,checks=0,bulk=0;
const u=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return ((seed>>>0)+.5)/4294967296};
function ck(x){if(!x)throw Error("assert "+checks);checks++}
function intervalCounts(days,w){
 let byId=new Map(),T=days.length,diff=new Int32Array(T+1);
 for(let t=0;t<T;t++)for(let id of days[t]){if(id===null)continue;let a=byId.get(id);if(!a){a=[];byId.set(id,a)}a.push(t)}
 let intervals=0;
 function add(a,b){diff[a]++;diff[Math.min(T,b+1)]--;intervals++}
 for(let a of byId.values()){let l=a[0],r=l+w-1;for(let j=1;j<a.length;j++)if(a[j]<=r+1)r=Math.max(r,a[j]+w-1);else{add(l,r);l=a[j];r=l+w-1}add(l,r)}
 let z=0;return {counts:Array.from(diff.slice(0,T),x=>(z+=x)),intervals}
}
function compare(days,w){
 let daily=days.map(d=>new Set(d.filter(x=>x!==null))),ref=new Map(),broken=new Set(),sum=0,res=[],counts=intervalCounts(days,w),changes=0,scan=0;
 for(let t=0;t<days.length;t++){
  if(t>=w){sum-=daily[t-w].size;for(let x of daily[t-w]){let c=ref.get(x);ck(c>0);if(c===1)ref.delete(x);else ref.set(x,c-1);broken.delete(x);changes++}}
  sum+=daily[t].size;for(let x of daily[t]){ref.set(x,(ref.get(x)??0)+1);broken.add(x);changes++}
  let oracle=new Set();for(let k=Math.max(0,t-w+1);k<=t;k++)for(let x of days[k]){scan++;if(x!==null)oracle.add(x)}
  ck(ref.size===oracle.size);ck(counts.counts[t]===oracle.size);ck(sum>=oracle.size);ck(broken.size<=oracle.size);
  ck([...oracle].every(x=>ref.has(x)));res.push({truth:oracle.size,sum,broken:broken.size});bulk++;
 }
 return {res,changes,scan,intervals:counts.intervals}
}
let stats=[];
for(let pattern of ["returning","mixed","mostly-new"])for(let w of [1,7,30,60]){
 let z={pattern,w,n:0,over:0,under:0,sumWrong:0,brokenWrong:0,truth:0,zero:0,changes:0,scan:0,intervals:0};
 // paired layouts via same seed reset per pattern so windows see same streams
 seed=475913+["returning","mixed","mostly-new"].indexOf(pattern)*19613;
 for(let rep=0;rep<50;rep++){
  let days=Array.from({length:90},(_,t)=>{let a=[];if(u()<.12)return a;
   for(let j=0;j<80;j++){let id=u()<({returning:.9,mixed:.5,"mostly-new":.05}[pattern])?Math.floor(u()*100):100+t*80+j;a.push(id);if(u()<.25)a.push(id);if(u()<.08)a.push(null)}return a});
  let o=compare(days,w);z.changes+=o.changes;z.scan+=o.scan;z.intervals+=o.intervals;
  for(let x of o.res){z.n++;z.truth+=x.truth;z.over+=x.sum-x.truth;z.under+=x.truth-x.broken;z.sumWrong+=x.sum!==x.truth;z.brokenWrong+=x.broken!==x.truth;z.zero+=x.truth===0}
 }
 stats.push(z)
}
let exhaustive=0;
for(let mask=0;mask<4096;mask++){
 let days=Array.from({length:4},(_,t)=>Array.from({length:3},(_,i)=>i).filter(i=>mask&(1<<(3*t+i))));
 for(let w=1;w<=4;w++){compare(days,w);exhaustive++}
}
return {checks,bulk,exhaustive,stats}
}
const first=study(),second=study();
if(JSON.stringify(first)!==JSON.stringify(second))throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
```
