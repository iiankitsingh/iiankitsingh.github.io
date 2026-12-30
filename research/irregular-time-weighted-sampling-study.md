# Irregular logging: time-weighted averages when observations are preferentially sampled

Independent synthetic reproducibility study, December 2026. This evaluates different data aggregation estimators for a fictitious two-state sensor, not a production system or upstream defect.

## Design

For each transition probability q = 0.002, 0.02 or 0.1 per minute, generate 600 binary-state traces of 1,440 one-minute intervals. Initial state is equally likely; each subsequent state flips independently with probability q. Values are 0 or 10 in the first scenario and 2 or 12 after an additive shift. True mean is the integral of the piecewise-constant process divided by 1,440, exactly the mean of the full grid excluding the final boundary.

Observations always include both boundaries. Random logging at interior minutes is either uniform (probability 0.15), preferential (0.80 in the high state and 0.05 in the low state), or weak positivity (0.80 high and 0.005 low). A separate complete-event control records every actual state transition plus boundaries. The same underlying trace is used across the four logging policies and both additive shifts.

Compare:
- Ordinary mean of recorded values, excluding the terminal boundary;
- Last observation carried forward (LOCF) and trapezoidal linear interpolation over the recorded intervals;
- Horvitz-Thompson (HT) sum of observed values divided by their known sampling probabilities and total grid length;
- Self-normalized IPW mean with the same probabilities.

The HT and IPW estimators use oracle logging probabilities; they are not calculated for the deterministic event-only design. HT is design-unbiased conditional on the full trace under the independent Bernoulli design. The ratio estimator is not claimed to be exactly unbiased. LOCF is exact when every true state change is recorded; linear interpolation models an uninterrupted slope between recorded points, which can be wrong for a step process.

## Results

Bias and RMSE are calculated over 600 traces relative to the exact full-grid mean. Observations exclude the final boundary. The shifted RMSE column uses identical random draws, adding 2 to every observed and latent value; this stress test distinguishes estimators that depend on the absolute origin.

| Flip probability | Logging policy | Mean records | Estimator | Bias (0/10) | RMSE (0/10) | RMSE (2/12) |
|---:|---|---:|---|---:|---:|---:|
| 0.002 | uniform | 217.3 | Observation mean | 0.01395 | 0.27414 | 0.27414 |
| 0.002 | uniform | 217.3 | LOCF | -0.00017 | 0.07362 | 0.07362 |
| 0.002 | uniform | 217.3 | Linear interpolation | -0.00017 | 0.05070 | 0.05070 |
| 0.002 | uniform | 217.3 | HT | 0.00483 | 0.46060 | 0.55389 |
| 0.002 | uniform | 217.3 | Self-normalized IPW | 0.01463 | 0.27326 | 0.27326 |
| 0.002 | preferential | 611.8 | Observation mean | 3.60805 | 4.07424 | 4.07424 |
| 0.002 | preferential | 611.8 | LOCF | 0.17064 | 0.25278 | 0.25278 |
| 0.002 | preferential | 611.8 | Linear interpolation | 0.16857 | 0.22464 | 0.22464 |
| 0.002 | preferential | 611.8 | HT | 0.00193 | 0.09477 | 0.19678 |
| 0.002 | preferential | 611.8 | Self-normalized IPW | 0.02135 | 0.33158 | 0.33158 |
| 0.002 | weak positivity | 579.5 | Observation mean | 4.45993 | 5.14936 | 5.14936 |
| 0.002 | weak positivity | 579.5 | LOCF | 1.22943 | 1.69878 | 1.69878 |
| 0.002 | weak positivity | 579.5 | Linear interpolation | 1.21604 | 1.53016 | 1.53016 |
| 0.002 | weak positivity | 579.5 | HT | 0.00383 | 0.09290 | 0.54984 |
| 0.002 | weak positivity | 579.5 | Self-normalized IPW | 0.27352 | 1.16996 | 1.16996 |
| 0.002 | complete events | 3.7 | Observation mean | -0.02135 | 2.23816 | 2.23816 |
| 0.002 | complete events | 3.7 | LOCF | 0.00000 | 0.00000 | 0.00000 |
| 0.002 | complete events | 3.7 | Linear interpolation | 0.06614 | 2.19288 | 2.19288 |
| 0.02 | uniform | 216.3 | Observation mean | 0.01716 | 0.31320 | 0.31320 |
| 0.02 | uniform | 216.3 | LOCF | 0.00313 | 0.21563 | 0.21563 |
| 0.02 | uniform | 216.3 | Linear interpolation | 0.00149 | 0.16661 | 0.16661 |
| 0.02 | uniform | 216.3 | HT | 0.00619 | 0.45057 | 0.54395 |
| 0.02 | uniform | 216.3 | Self-normalized IPW | 0.01727 | 0.31424 | 0.31424 |
| 0.02 | preferential | 617.5 | Observation mean | 4.33601 | 4.38954 | 4.38954 |
| 0.02 | preferential | 617.5 | LOCF | 1.31858 | 1.37844 | 1.37844 |
| 0.02 | preferential | 617.5 | Linear interpolation | 1.33217 | 1.37114 | 1.37114 |
| 0.02 | preferential | 617.5 | HT | 0.00116 | 0.09572 | 0.19431 |
| 0.02 | preferential | 617.5 | Self-normalized IPW | 0.02443 | 0.39879 | 0.39879 |
| 0.02 | weak positivity | 585.2 | Observation mean | 4.88630 | 4.96382 | 4.96382 |
| 0.02 | weak positivity | 585.2 | LOCF | 3.88486 | 3.98766 | 3.98766 |
| 0.02 | weak positivity | 585.2 | Linear interpolation | 3.88622 | 3.97233 | 3.97233 |
| 0.02 | weak positivity | 585.2 | HT | 0.00193 | 0.09360 | 0.54899 |
| 0.02 | weak positivity | 585.2 | Self-normalized IPW | 0.48964 | 1.64864 | 1.64864 |
| 0.02 | complete events | 29.8 | Observation mean | -0.04082 | 0.87969 | 0.87969 |
| 0.02 | complete events | 29.8 | LOCF | 0.00000 | 0.00000 | 0.00000 |
| 0.02 | complete events | 29.8 | Linear interpolation | -0.04192 | 0.87122 | 0.87122 |
| 0.1 | uniform | 217.0 | Observation mean | 0.00693 | 0.30595 | 0.30595 |
| 0.1 | uniform | 217.0 | LOCF | -0.01045 | 0.34762 | 0.34762 |
| 0.1 | uniform | 217.0 | Linear interpolation | -0.00639 | 0.29188 | 0.29188 |
| 0.1 | uniform | 217.0 | HT | 0.01202 | 0.45519 | 0.55757 |
| 0.1 | uniform | 217.0 | Self-normalized IPW | 0.00820 | 0.30588 | 0.30588 |
| 0.1 | preferential | 610.0 | Observation mean | 4.41352 | 4.42617 | 4.42617 |
| 0.1 | preferential | 610.0 | LOCF | 3.19801 | 3.21992 | 3.21992 |
| 0.1 | preferential | 610.0 | Linear interpolation | 3.20001 | 3.21683 | 3.21683 |
| 0.1 | preferential | 610.0 | HT | -0.00250 | 0.09736 | 0.20521 |
| 0.1 | preferential | 610.0 | Self-normalized IPW | 0.02874 | 0.43112 | 0.43112 |
| 0.1 | weak positivity | 577.5 | Observation mean | 4.95082 | 4.96705 | 4.96705 |
| 0.1 | weak positivity | 577.5 | LOCF | 4.75271 | 4.76990 | 4.76990 |
| 0.1 | weak positivity | 577.5 | Linear interpolation | 4.74815 | 4.76448 | 4.76448 |
| 0.1 | weak positivity | 577.5 | HT | -0.00110 | 0.09236 | 0.53604 |
| 0.1 | weak positivity | 577.5 | Self-normalized IPW | 0.44187 | 1.51985 | 1.51985 |
| 0.1 | complete events | 145.0 | Observation mean | 0.01987 | 0.41194 | 0.41194 |
| 0.1 | complete events | 145.0 | LOCF | 0.00000 | 0.00000 | 0.00000 |
| 0.1 | complete events | 145.0 | Linear interpolation | 0.02198 | 0.41310 | 0.41310 |

Under weak positivity and rapidly changing states (q=0.1), the ordinary sample mean was biased upward by 4.95082 units; LOCF still had 4.75271 units of upward bias because low states were rarely logged. Merely weighting by elapsed time did not recover unobserved state changes. When all transitions were logged, LOCF reconstructed the exact mean on every trace, at all transition rates. This separates event-driven logging with known state changes from preferential observation that can miss them.

HT was much more accurate in the 0/10 weak-positivity scenario than self-normalized IPW because the under-observed state had a literal zero value: its contribution to the HT sum is zero. Adding 2 to every value leaves sampling unchanged but increases HT RMSE at q=0.1 from 0.09236 to 0.53604. The other estimators' bias and RMSE were translation-invariant within numeric tolerance. The favorable baseline HT variance is not a universal property.

## Verification and limitations

The primary experiment was executed twice in a JavaScript V8 runtime with a deterministic seeded xorshift32 generator, yielding identical serialized results. Each baseline contains 1,800 latent traces and 7,200 trace-policy evaluations. The shifted scenario uses the same random paths, not additional independent traces. Scalar grid expansion verified LOCF independently for 144 selected traces per baseline; complete-event exactness checked for all 1,800 traces per baseline. An additional exhaustive oracle checked 1,016 short binary traces, and the paired shift invariance checks described above passed. This is a bounded synthetic experiment with known sampling probabilities, a two-state process and fixed boundaries; it does not address unknown logging mechanisms, measurement errors, censoring, or continuous signals with unseen high-frequency transitions. No Timescale library code is directly tested. Background: [TimescaleDB Toolkit time-weighted average documentation](https://github.com/timescale/timescaledb-toolkit/blob/main/docs/time_weighted_average.md); [Statistics Canada on unequal-probability design-based estimation](https://www150.statcan.gc.ca/n1/pub/12-001-x/2022002/article/00001/04-eng.htm).

## Reproduce

Run this self-contained JavaScript in a modern Node.js or V8-compatible JavaScript runtime; no dependencies or external data.

```javascript
function study(base=0){
let x=20261231>>>0;const rand=()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296};
const R=600,N=1440,results=[];let checks=0;
for(const q of [.002,.02,.1]){
 let modes=['uniform','preferential','weak positivity','complete events'];
 let accum=modes.map(()=>({sum:new Float64Array(5),ss:new Float64Array(5),count:0}));
 for(let r=0;r<R;r++){
  let y=new Float64Array(N+1);y[0]=rand()<.5?base:10+base;
  let truth=y[0];for(let t=1;t<=N;t++){y[t]=rand()<q?10+2*base-y[t-1]:y[t-1];if(t<N)truth+=y[t]}truth/=N;
  for(let mode=0;mode<4;mode++){
   let idx=[0],prob=[1];
   for(let t=1;t<N;t++){let p=mode===0?.15:y[t]>base?.8:mode===1?.05:.005;if(mode===3?y[t]!==y[t-1]:rand()<p){idx.push(t);prob.push(p)}}
   idx.push(N);let sum=0,loc=0,lin=0,ht=0,wt=0;
   for(let k=0;k<idx.length-1;k++){let i=idx[k],j=idx[k+1],d=j-i,v=y[i];sum+=v;loc+=d*v;lin+=d*(v+y[j])/2;ht+=v/prob[k];wt+=1/prob[k]}
   let n=idx.length-1;let a=[sum/n,loc/N,lin/N,ht/N,ht/wt];if(mode===3&&Math.abs(a[1]-truth)>1e-12)throw Error('event error');if(mode===3)checks++;
   if(r<12){let b=0;let j=0;for(let t=0;t<N;t++){while(idx[j+1]<=t)j++;b+=y[idx[j]]}if(Math.abs(b/N-a[1])>1e-12)throw Error('oracle error');checks++}
   for(let j=0;j<(mode===3?3:5);j++){let d=a[j]-truth;accum[mode].sum[j]+=d;accum[mode].ss[j]+=d*d}
   accum[mode].count+=n
  }
 }
 for(let mode=0;mode<4;mode++){let z=accum[mode];results.push({q,mode:modes[mode],observations:z.count/R,bias:[...z.sum].slice(0,mode===3?3:5).map(v=>v/R),rmse:[...z.ss].slice(0,mode===3?3:5).map(v=>Math.sqrt(v/R))})}
}
return {results,checks}
}

let exhaustive=0;
for(let n=2;n<=8;n++)for(let bits=0;bits<(1<<(n+1));bits++){
  let y=Array.from({length:n+1},(_,i)=>(bits>>i)&1);
  let idx=[0,...Array.from({length:n-1},(_,i)=>i+1).filter(i=>y[i]!==y[i-1]),n];
  let total=0;for(let j=0;j<idx.length-1;j++)total+=(idx[j+1]-idx[j])*y[idx[j]];
  if(total!==y.slice(0,n).reduce((a,b)=>a+b,0))throw Error("failed");
  exhaustive++;
}
const a=[study(0),study(2)],b=[study(0),study(2)];
if(JSON.stringify(a)!==JSON.stringify(b))throw Error("non-reproducible");
for(let i=0;i<a[0].results.length;i++){
  let r=a[0].results[i],s=a[1].results[i];
  if(r.observations!==s.observations)throw Error("shift changed sample");
  for(let j of [0,1,2,...(r.mode==="complete events"?[]:[4])])
    if(Math.abs(r.bias[j]-s.bias[j])>1e-10||Math.abs(r.rmse[j]-s.rmse[j])>1e-10)throw Error("shift invariance");
}
console.log(JSON.stringify({exhaustive,a},null,2));
```
