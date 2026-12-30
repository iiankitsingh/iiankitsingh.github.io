# Discrete forecast calibration: pooled randomized PIT can hide subgroup errors

Independent synthetic probabilistic forecast validation, 31 December 2026. No production or personal information; no upstream defect is claimed.

## Question

For a discrete forecast, F(Y) is non-uniform even when F is the correct predictive CDF (probability masses create jumps). Use a randomized probability integral transform L+U(H-L), where L=F(Y-1), H=F(Y) and U is independent uniform. A deterministic fractional-bin version averages the bin-membership probabilities over that interval. But even a perfectly uniform pooled randomized PIT is not sufficient evidence of conditional calibration.

## Experiment

Five possible counts (0 through 4), two equally frequent observed groups, and three explicit paired probability distributions:
- Moderate separation: [.75,.15,.07,.02,.01] vs [.15,.15,.20,.25,.25].
- Weak separation: [.45,.25,.15,.10,.05] vs [.35,.25,.20,.12,.08].
- High zero-inflation contrast: [.90,.04,.03,.02,.01] vs [.05,.10,.15,.25,.45].

Compare accurate group-conditional distributions, an unconditional equal mixture used in both groups, and swapped group distributions. For each regime draw 120 independent balanced panels of 2,000 observations with an independent uniform per observation, shared across forecasts for pairing. Total 720,000 outcomes and 2,160,000 forecast-evaluation cases. Deterministic ECMAScript V8 simulation with seeded xorshift32; no external model training.

Calculate ten-bin pooled and group PIT histograms. Report their total variation distance from ten-bin uniform (half the sum of absolute bin probability deviations). Compute the exact expected randomized histogram by intersecting each forecast CDF jump with each bin and weighting fractional overlaps using the true observation mass. Also compute exact expected logarithmic score and ranked probability score (RPS, sum over four nontrivial thresholds of squared CDF/outcome-indicator errors); lower scores are better.

## Results

| Scenario | Forecast | Raw pooled TV | Randomized pooled TV | Fractional pooled TV | Exact group TV A/B | Expected log score | Expected RPS |
|---|---|---:|---:|---:|---|---:|---:|
| moderate separation | conditional | 0.5502 | 0.0018 | 0.0013 | 0.0000 / 0.0000 | 1.1975 | 0.5457 |
| moderate separation | pooled | 0.5000 | 0.0019 | 0.0010 | 0.3000 / 0.3000 | 1.4498 | 0.7954 |
| moderate separation | swapped | 0.6065 | 0.4731 | 0.4731 | 0.6000 / 0.6000 | 2.4253 | 1.5442 |
| weak separation | conditional | 0.4000 | 0.0035 | 0.0015 | 0.0000 / 0.0000 | 1.4315 | 0.6668 |
| weak separation | pooled | 0.6000 | 0.0040 | 0.0012 | 0.0500 / 0.0500 | 1.4386 | 0.6727 |
| weak separation | swapped | 0.4000 | 0.0222 | 0.0226 | 0.1000 / 0.1000 | 1.4601 | 0.6902 |
| high zero inflation contrast | conditional | 0.6501 | 0.0015 | 0.0009 | 0.0000 / 0.0000 | 0.9118 | 0.4089 |
| high zero inflation contrast | pooled | 0.5402 | 0.0025 | 0.0013 | 0.4143 / 0.4143 | 1.3648 | 0.9062 |
| high zero inflation contrast | swapped | 0.7553 | 0.7386 | 0.7387 | 0.8200 / 0.8500 | 3.3922 | 2.3981 |

With high contrast in zero frequency, the correct model has ordinary pooled PIT TV 0.6501 but randomized TV 0.0015. The deliberately pooled forecast also has almost uniform pooled randomized PIT (TV 0.0025), although the exact group divergences are 0.4143 each. Its expected RPS is 0.9062 versus 0.4090 for the correct conditional model. Therefore aggregate PIT uniformity can miss a materially inferior conditional forecast; examine relevant group diagnostics and proper scores.

The pooled forecast is actually correct for an outcome sampled from the marginal mixture; aggregate PIT equality is an expected property, not a statistical test failure or evidence of a package bug. At a true distribution, randomization spreads each atom over its own forecast jump interval. The conditional expectation of a randomized histogram is the fractional-bin histogram, eliminating the extra independent randomization noise.

## Verification

Two complete executions yielded identical serialized results and 4,320,072 assertions passed per run. Checks include randomized interval membership, conservation of fractional histogram probability, exact expected histogram normalization, analytic uniform mixture and correctly specified conditional controls, and the RPS excess-risk identity: expected excess RPS equals the sum of squared forecast-versus-true CDF differences over the thresholds. The simulation checks are not independent statistical observations.

Limitations: balanced groups, finite count domain, independent observations, known distributions, ten bins only. Histograms may conceal deviations within bins; these descriptive TV values are not hypothesis-test p-values. When choosing subgroups retrospectively or using serially dependent observations, account for multiple comparisons and dependence. The study does not establish operational performance or evaluate any library's implementation.

References:
- [Czado, Gneiting and Held, Predictive Model Assessment for Count Data (2009)](https://doi.org/10.1111/j.1541-0420.2009.01191.x)
- [Gneiting, Balabdaoui and Raftery, Probabilistic forecasts, calibration and sharpness (2007)](https://doi.org/10.1111/j.1467-9868.2007.00587.x)

## Reproduction

```javascript
function study(){
let seed=8176391,checks=0;
const u=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return ((seed>>>0)+.5)/4294967296};
function ck(x){if(!x)throw Error("check "+checks);checks++}
const B=10,N=2000,R=120,groups=[[[.75,.15,.07,.02,.01],[.15,.15,.2,.25,.25]],[[.45,.25,.15,.1,.05],[.35,.25,.2,.12,.08]],[[.90,.04,.03,.02,.01],[.05,.10,.15,.25,.45]]];
function cdf(p){let s=0;return [0,...p.map(x=>s+=x)]}
function bin(x){return Math.min(B-1,Math.max(0,Math.floor(x*B)))}
function rps(p,y){let a=cdf(p);return a.slice(1,-1).reduce((s,x,i)=>s+(x-(y<=i?1:0))**2,0)}
function masses(truth,p){let a=cdf(p),m=Array(B).fill(0);for(let y=0;y<p.length;y++)for(let j=0;j<B;j++)m[j]+=truth[y]*Math.max(0,Math.min(a[y+1],(j+1)/B)-Math.max(a[y],j/B))/p[y];return m}
function tv(x){return x.reduce((s,v)=>s+Math.abs(v-1/B),0)/2}
function draw(p,v){let s=0;for(let y=0;y<p.length;y++){s+=p[y];if(v<s)return y}return p.length-1}
let result=[];
for(let [g,truths] of groups.entries()){
 let pooled=truths[0].map((v,i)=>(v+truths[1][i])/2);
 const models={conditional:truths,pooled:[pooled,pooled],swapped:[truths[1],truths[0]]};
 let agg={};
 for(let [name,ps] of Object.entries(models)){
  let exact=truths.map((q,k)=>masses(q,ps[k])),exLog=0,exRps=0;
  for(let k=0;k<2;k++){let q=truths[k],p=ps[k],cq=cdf(q),cp=cdf(p);
   ck(Math.abs(exact[k].reduce((s,x)=>s+x,0)-1)<1e-12);
   let baseline=q.reduce((s,v,y)=>s+v*rps(q,y),0),loss=q.reduce((s,v,y)=>s+v*rps(p,y),0),identity=cp.slice(1,-1).reduce((s,v,j)=>s+(v-cq[j+1])**2,0);
   ck(Math.abs(loss-baseline-identity)<1e-12);
   exRps+=loss/2;exLog+=q.reduce((s,v,y)=>s-v*Math.log(p[y]),0)/2;
  }
  let exactPool=exact[0].map((x,j)=>(x+exact[1][j])/2);
  if(name!=="swapped")ck(tv(exactPool)<1e-12);
  if(name==="conditional")ck(exact.every(x=>tv(x)<1e-12));
  agg[name]={g,name,exactPooledTV:tv(exactPool),exactGroupTV:exact.map(tv),expectedLog:exLog,expectedRPS:exRps,raw:[Array(B).fill(0),Array(B).fill(0)],randomized:[Array(B).fill(0),Array(B).fill(0)],fractional:[Array(B).fill(0),Array(B).fill(0)],log:0,rps:0};
 }
 for(let r=0;r<R;r++)for(let k=0;k<2;k++)for(let i=0;i<N/2;i++){
  let y=draw(truths[k],u()),z=u();
  for(let [name,ps] of Object.entries(models)){
   let p=ps[k],a=cdf(p),lo=a[y],hi=a[y+1],v=lo+z*(hi-lo),o=agg[name];
   ck(v>=lo&&v<=hi&&hi<=1+1e-12);
   o.raw[k][bin(hi)]++;o.randomized[k][bin(v)]++;
   let accumulated=0;for(let j=0;j<B;j++){let f=Math.max(0,Math.min(hi,(j+1)/B)-Math.max(lo,j/B))/(hi-lo);o.fractional[k][j]+=f;accumulated+=f}ck(Math.abs(accumulated-1)<1e-12);
   o.log-=Math.log(p[y]);o.rps+=rps(p,y);
  }
 }
 for(let o of Object.values(agg)){
  for(let key of ["raw","randomized","fractional"]){
   let group=o[key].map(x=>x.map(v=>v/(R*N/2)));ck(group.every(x=>Math.abs(x.reduce((s,v)=>s+v,0)-1)<1e-10));o[key+"PooledTV"]=tv(group[0].map((x,j)=>(x+group[1][j])/2));o[key+"GroupTV"]=group.map(tv);
  }
  o.log/=N*R;o.rps/=N*R;result.push(o);
 }
}
return {checks,result}
}
const first=study(),second=study();
if(JSON.stringify(first)!==JSON.stringify(second))throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
```
