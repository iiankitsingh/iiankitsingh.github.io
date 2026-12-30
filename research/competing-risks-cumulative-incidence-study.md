# Competing risks: absolute failure probability versus net failure probability

Independent synthetic reliability and time-to-event analysis, 31 December 2026. No actual service or equipment data; no package-specific defect is claimed.

## Background

An item may fail in service or be permanently retired before it fails. Retirement is a competing event; treating it as ordinary loss to follow-up changes the quantity estimated. An independent observation-censoring process is different: it hides the eventual outcome rather than precluding it.

## Methods

Use independent exponential clocks for failure (rate a), retirement (rate b) and loss to follow-up (rate c, zero means none). Observe the earliest clock. For horizons 1,3,5, theoretical actual failure incidence is a/(a+b) * (1-exp(-(a+b)*t)); the hypothetical net failure risk in this particular model is 1-exp(-a*t). The latter is not automatically a causal intervention effect in arbitrary real data.

Four rate pairs (a,b): (.1,0), (.1,.1), (.1,.5), (.15,.5). Censoring rates 0 and .2, cohort sizes 200 and 1,000, 150 independent cohorts per combination. Total 2,400 datasets, 1,440,000 synthetic records and 7,200 horizon evaluations. All calculations used deterministic xorshift32-generated uniforms with exponential inverse transforms and ECMAScript Number in V8.

At each distinct observed time with risk set Y, count type-1 events d1, type-2 events d2 and censors. Compute Aalen–Johansen incidence updates F_j += S_previous*d_j/Y; update event-free survival by multiplying by 1-(d1+d2)/Y. For the cause-specific Kaplan–Meier complement, multiply survival by 1-d1/Y (retirements removed after each time). Also compute the raw fraction of all enrolled records with observed failures, which ignores observation censoring. Simultaneous event and censor exits share the pre-time risk set, consistent with censoring following events at the same recorded time.

## Results

Mean estimates at time 5, all in percent. Full output includes every horizon, RMSE and net-risk reference.

| Failure rate | Retirement rate | Censor rate | n | True incidence | Aalen–Johansen | 1-KM | Raw observed failure fraction | Still at risk |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | 0 | 200 | 39.35 | 38.91 | 38.91 | 38.91 | 61.09 |
| 0.1 | 0 | 0 | 1000 | 39.35 | 39.16 | 39.16 | 39.16 | 60.84 |
| 0.1 | 0 | 0.2 | 200 | 39.35 | 38.96 | 38.96 | 25.52 | 22.44 |
| 0.1 | 0 | 0.2 | 1000 | 39.35 | 39.12 | 39.12 | 25.77 | 22.45 |
| 0.1 | 0.1 | 0 | 200 | 31.61 | 31.72 | 39.81 | 31.72 | 36.17 |
| 0.1 | 0.1 | 0 | 1000 | 31.61 | 31.55 | 39.29 | 31.55 | 36.80 |
| 0.1 | 0.1 | 0.2 | 200 | 31.61 | 31.47 | 39.00 | 21.58 | 13.53 |
| 0.1 | 0.1 | 0.2 | 1000 | 31.61 | 31.55 | 39.26 | 21.61 | 13.67 |
| 0.1 | 0.5 | 0 | 200 | 15.84 | 15.69 | 38.35 | 15.69 | 5.06 |
| 0.1 | 0.5 | 0 | 1000 | 15.84 | 15.81 | 39.17 | 15.81 | 5.05 |
| 0.1 | 0.5 | 0.2 | 200 | 15.84 | 16.31 | 40.32 | 12.64 | 1.83 |
| 0.1 | 0.5 | 0.2 | 1000 | 15.84 | 15.79 | 39.60 | 12.20 | 1.79 |
| 0.15 | 0.5 | 0 | 200 | 22.18 | 22.28 | 53.55 | 22.28 | 3.86 |
| 0.15 | 0.5 | 0 | 1000 | 22.18 | 22.21 | 52.70 | 22.21 | 3.87 |
| 0.15 | 0.5 | 0.2 | 200 | 22.18 | 21.83 | 51.08 | 17.18 | 1.49 |
| 0.15 | 0.5 | 0.2 | 1000 | 22.18 | 22.08 | 52.35 | 17.37 | 1.44 |

With n=1,000, failure rate .1, retirement .5 and independent censoring .2, actual five-unit failure incidence is 15.84%; mean AJ 15.79%, cause-specific 1-KM 39.60%, raw fraction 12.20%. Their RMSE relative to the absolute incidence target is respectively 1.30, 24.26 and 3.76 percentage points. Three summaries differ because they answer different questions or ignore observation loss. In the no-retirement and no-loss control, all three methods agree to numerical precision.

A policy comparison can also reverse rank ordering: a cohort with hazard .15 plus retirement .5 has true five-unit failure incidence 22.18%, lower than a cohort with hazard .1 and no retirement (39.35%), despite the larger failure hazard. Interpret absolute event probability separately from cause-specific rates; the competing event itself may carry costs and cannot be ignored when assessing a policy.

## Validation

4,719,021 checks per run, two complete identical serialized executions. At every processed time verify valid risk-set counts, nonnegative and monotone state probabilities, conservation of total mass and ordering of cause-specific complement versus actual estimated incidence. Compare no-loss AJ against direct empirical incidence and no-competing-event AJ against KM. Independently integrate the analytic incidence density with Simpson quadrature for 12 rate/horizon combinations. A hand-calculated tied-events/censoring fixture validates group handling and reversal of input order. Check counts are deterministic assertions, not independent statistical observations.

Limitations: independent clocks, constant rates, no delayed entry, no recurrent events, no informative observation loss; small late risk sets warrant caution. No confidence intervals or estimation of cause-specific covariate effects; no inference regarding actual equipment, individual medical outcomes or operational policy. Use existing validated survival/multistate implementations for production work and report the target and at-risk counts.

References:
- [R survival package methods vignette](https://cran.r-project.org/web/packages/survival/vignettes/methods.pdf), Aalen–Johansen and risk-set updates.
- [Competing risks and multistate models, survivalVignettes](https://cran.r-project.org/web/packages/survivalVignettes/vignettes/tutorial.html).
- [Understanding competing risks: a simulation point of view](https://pmc.ncbi.nlm.nih.gov/articles/PMC3135581/).

## Reproduction

```javascript
function study(){
let seed=14285723,checks=0;
const U=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return ((seed>>>0)+.5)/4294967296};
const expTime=r=>r===0?Infinity:-Math.log(U())/r;
function ck(x){if(!x)throw Error("check "+checks);checks++}
function curves(rows,hs){
 let sorted=rows.slice().sort((a,b)=>a[0]-b[0]),Y=rows.length,S=1,F1=0,F2=0,K=1,i=0,out=[];
 for(let h of hs){
  while(i<sorted.length&&sorted[i][0]<=h){
   let t=sorted[i][0],d1=0,d2=0,c=0;
   while(i<sorted.length&&sorted[i][0]===t){let e=sorted[i++][1];if(e===1)d1++;else if(e===2)d2++;else c++}
   ck(Y>=d1+d2+c&&Y>0);
   let old=S,prev1=F1,prev2=F2;
   F1+=S*d1/Y;F2+=S*d2/Y;S*=1-(d1+d2)/Y;K*=1-d1/Y;Y-=d1+d2+c;
   ck(S>=-1e-12&&S<=old+1e-12&&F1>=prev1-1e-12&&F2>=prev2-1e-12);
   ck(Math.abs(S+F1+F2-1)<1e-10);ck(1-K>=F1-1e-10);
  }
  out.push({f1:F1,f2:F2,s:S,km:1-K,risk:Y/rows.length});
 }
 return out
}
const hs=[1,3,5],scenarios=[[.1,0],[.1,.1],[.1,.5],[.15,.5]],out=[];
for(let [a,b] of scenarios)for(let h of hs){
 let exact=a/(a+b)*(-Math.expm1(-(a+b)*h)),integral=0,steps=1000,dt=h/steps;
 for(let i=0;i<=steps;i++)integral+=(i===0||i===steps?1:i%2?4:2)*a*Math.exp(-(a+b)*i*dt)*dt/3;
 ck(Math.abs(integral-exact)<1e-12)
}
for(let [a,b] of scenarios)for(let c of [0,.2])for(let n of [200,1000]){
 let acc=hs.map(h=>({a,b,c,n,h,runs:150,aj:0,km:0,raw:0,ajSE:0,kmSE:0,rawSE:0,risk:0}));
 for(let rep=0;rep<150;rep++){
  let rows=Array.from({length:n},()=>{let x=expTime(a),y=expTime(b),z=expTime(c);return x<y&&x<z?[x,1]:y<z?[y,2]:[z,0]});
  let est=curves(rows,hs);
  for(let j=0;j<hs.length;j++){let h=hs[j],r=acc[j],e=est[j],truth=a/(a+b)*(-Math.expm1(-(a+b)*h)),raw=rows.filter(x=>x[0]<=h&&x[1]===1).length/n;
   if(c===0){ck(Math.abs(e.f1-raw)<1e-10);ck(Math.abs(e.f2-rows.filter(x=>x[0]<=h&&x[1]===2).length/n)<1e-10)}
   if(b===0)ck(Math.abs(e.f1-e.km)<1e-10);
   r.aj+=e.f1;r.km+=e.km;r.raw+=raw;r.ajSE+=(e.f1-truth)**2;r.kmSE+=(e.km-truth)**2;r.rawSE+=(raw-truth)**2;r.risk+=e.risk;
  }
 }
 for(let r of acc){let truth=a/(a+b)*(-Math.expm1(-(a+b)*r.h)),net=-Math.expm1(-a*r.h);out.push({...r,truth,net,aj:r.aj/r.runs,km:r.km/r.runs,raw:r.raw/r.runs,ajRMSE:Math.sqrt(r.ajSE/r.runs),kmRMSE:Math.sqrt(r.kmSE/r.runs),rawRMSE:Math.sqrt(r.rawSE/r.runs),risk:r.risk/r.runs})}
}
// Tied events and censoring at time 1: 6 at risk, one of each type and one censor.
// At time 2: 3 at risk, one failure; at time 3: 2 at risk, one retirement.
const fixture=[[1,1],[1,2],[1,0],[2,1],[3,2],[6,0]];
const f=curves(fixture,[1,2,3]);
ck(Math.abs(f[0].f1-1/6)<1e-12);ck(Math.abs(f[1].f1-7/18)<1e-12);ck(Math.abs(f[2].f2-7/18)<1e-12);ck(Math.abs(f[2].s-2/9)<1e-12);
let rev=curves(fixture.slice().reverse(),[1,2,3]);ck(JSON.stringify(f)===JSON.stringify(rev));
return {checks,out}
}
const first=study(),second=study();
if(JSON.stringify(first)!==JSON.stringify(second))throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
```
