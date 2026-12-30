# Forecast evaluation when stockouts censor demand

Independent synthetic time-series validation, 30 December 2026. This study does not evaluate a real retailer or report a defect in an upstream package.

## Why the target matters

Retail sales can be lower than customer demand when inventory runs out. A demand forecast evaluated against sales without accounting for capacity may be incorrectly ranked. Conversely, censored-likelihood demand estimation can be unstable when very few observations reveal uncensored demand.

## Design

Use two known seasonal groups, weekdays and weekends, with independent daily Poisson latent demand and respective means 3 and 12. Stock available at the start of a day is known before demand arrives; observed sales Y=min(D,C), where C is capacity. Compare four scenarios:
- ample: C=40;
- moderate: C=4 weekdays, 10 weekends;
- tight: C=2 weekdays, 5 weekends;
- mixed: 35% of days independently have C=40, remaining days use tight limits.

For each training length (28,84,336 days) and capacity policy, generate 160 independent training and 140-day held-out periods. Total 1,920 independent train/test datasets and 268,800 held-out daily observations. Fit separate seasonal means with (a) average observed sales, ignoring censoring, and (b) Poisson censored log likelihood. If Y<C, use the ordinary Poisson probability; if Y=C, use P(D>=C), not P(D=C). For C=0, the observation adds no information. Optimize the latter within [.001,40] by bisection of the analytic score. Boundary fits are explicitly counted: the upper limit is an arbitrary simulation guard, not a proposed real-world regularizer.

The same independent held-out demand and capacity are used for both methods. Compare forecasts of latent demand against simulated latent D; then compare the unconverted demand estimates against observed sales (a deliberate target mismatch), and compare capacity-adjusted expected sales, E[min(Poisson(rate),C)], against actual sales. No post-outcome information is used to train the estimators.

## Results

All errors are mean squared errors (units squared). Bias is against the known mean demand, rather than realized noisy individual demand. Stockouts denote D>C (actual unmet demand detectable only in the simulator). Boundary counts are out of 320 group fits per row.

| Training days | Policy | Stockouts % | Naive bias | Censored bias | Demand MSE naive | Demand MSE censored | Raw sales MSE naive | Raw sales MSE censored | Adjusted sales MSE censored | Boundary fits |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 28 | ample | 0.0 | 0.004 | 0.004 | 6.156 | 6.156 | 6.156 | 6.156 | 6.156 | 0 |
| 28 | moderate | 32.0 | -0.960 | 0.880 | 7.535 | 29.900 | 1.592 | 32.284 | 1.586 | 17 |
| 28 | tight | 69.0 | -2.892 | 7.693 | 20.571 | 222.513 | 0.219 | 336.885 | 0.218 | 151 |
| 28 | mixed | 44.8 | -1.861 | 0.294 | 12.511 | 11.228 | 6.198 | 19.968 | 3.815 | 3 |
| 84 | ample | 0.0 | 0.030 | 0.030 | 5.683 | 5.683 | 5.683 | 5.683 | 5.683 | 0 |
| 84 | moderate | 31.8 | -0.971 | 0.023 | 7.592 | 6.009 | 1.567 | 4.021 | 1.565 | 0 |
| 84 | tight | 69.5 | -2.892 | 6.623 | 20.509 | 193.113 | 0.208 | 295.695 | 0.208 | 134 |
| 84 | mixed | 44.6 | -1.926 | 0.016 | 12.182 | 6.134 | 5.685 | 12.902 | 2.289 | 0 |
| 336 | ample | 0.0 | -0.011 | -0.011 | 5.590 | 5.590 | 5.590 | 5.590 | 5.590 | 0 |
| 336 | moderate | 32.2 | -0.962 | 0.017 | 7.652 | 5.711 | 1.520 | 3.631 | 1.519 | 0 |
| 336 | tight | 69.4 | -2.896 | 3.587 | 20.966 | 109.101 | 0.206 | 169.374 | 0.206 | 74 |
| 336 | mixed | 44.4 | -1.904 | -0.027 | 12.260 | 5.770 | 5.738 | 11.716 | 2.200 | 0 |

At 336 days under moderate stock limits:
- Latent demand MSE improves from 7.652 to 5.711 using the censored likelihood.
- The naive estimator has mean bias -0.962 versus +0.017 for the censored estimator.
- If the unconverted latent estimates are scored against observed sales, however, the naive estimator appears superior (1.520 vs 3.631). That is a mismatch of prediction target and label, not proof of superior demand forecasting.
- The censored model's correctly capacity-adjusted sales MSE is 1.519.

With tight capacity, the likelihood fit is not reliably identified from limited observations: 74/320 fits at the optimization boundaries, latent MSE 109.10 vs 20.97 for naive, despite adjusted sales MSE about 0.206. Thus a good sales forecast can coexist with poor demand estimates. The mixed policy, with occasional high capacity in the simulated data, reduces this identification problem: 336-day latent MSE 5.770 and 0/320 boundary fits. This is a controlled simulation, not a recommendation to change inventory policies without economic analysis.

## Validation and reproduction

Executed the following deterministic ECMAScript binary64 program in V8 twice, comparing serialized output for exact equality. 545,392 assertions per run passed. Checks include 56 independent Poisson truncated-moment vs survival-sum comparisons and finite-difference checks of the censored log-likelihood gradient; each fitted solution was compared against the likelihood of the naive estimate and checked for stationary or valid boundary behavior. Held-out sales are checked against capacity and latent demand, and predicted sales against the known cap. These are checks, not independent statistical observations. Use the full output for capacity-adjusted naive scores and other diagnostics.

Caveats: independent synthetic counts, correctly specified distribution, known true capacity, no stock dynamics, substitution, overdispersion or promotions, and no operational or profit conclusions. The loose upper bound influences estimates under severe censoring. In practice distinguish demand from sales, record capacity and censoring information, assess identification, and evaluate on uncensored observations when they are representative or use an appropriate explicitly justified missing-outcome model. Merely discarding stockout days may induce selection bias.

Source: [Trapero, Holgado de Frutos and Pedregal, Demand forecasting under lost sales stock policies, International Journal of Forecasting (2024)](https://doi.org/10.1016/j.ijforecast.2023.09.004). The present toy Poisson experiment is independent, not a replication of their model.

```javascript
function study(){
let s=8535134,checks=0;
const u=()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return ((s>>>0)+.5)/4294967296};
function ck(v){if(!v)throw Error("check "+checks);checks++}
function pois(l){let k=0,p=1,z=Math.exp(-l);do{k++;p*=u()}while(p>z);return k-1}
function pmf(l,k){let p=Math.exp(-l);for(let i=1;i<=k;i++)p*=l/i;return p}
function tail(l,c){if(c<=0)return 1;let p=pmf(l,c),sum=p;for(let k=c+1;k<300;k++){p*=l/k;sum+=p;if(p<1e-17*sum&&k>l)break}return sum}
function salesMean(l,c){let v=0;for(let k=1;k<=c;k++)v+=tail(l,k);return v}
function summaries(rows){let n=0,sum=0,censored={};for(let [y,c] of rows){if(y<c){n++;sum+=y}else censored[c]=(censored[c]??0)+1}return {n,sum,censored}}
function score(l,h){let z=h.sum/l-h.n;for(let [c,m] of Object.entries(h.censored)){c=+c;if(c>0)z+=m*pmf(l,c-1)/tail(l,c)}return z}
function ll(l,h){let z=h.sum*Math.log(l)-h.n*l;for(let [c,m] of Object.entries(h.censored))z+=m*Math.log(tail(l,+c));return z}
function fit(h){let lo=.001,hi=40;if(score(lo,h)<=0)return lo;if(score(hi,h)>=0)return hi;for(let i=0;i<60;i++){let mid=(lo+hi)/2;if(score(mid,h)>0)lo=mid;else hi=mid}return (lo+hi)/2}
let oracle=0;
for(let l of [.2,1,3,6,12,24,36])for(let c of [0,1,2,4,8,12,20,40]){
 let moment=0;for(let k=0;k<300;k++)moment+=Math.min(k,c)*pmf(l,k);
 ck(Math.abs(moment-salesMean(l,c))<1e-10);
 let h={n:4,sum:9,censored:{[c]:3}},d=1e-5*Math.max(1,l);
 ck(Math.abs((ll(l+d,h)-ll(l-d,h))/(2*d)-score(l,h))<1e-5);
 oracle++;
}
let out=[];
for(let n of [28,84,336])for(let capMode of ["ample","moderate","tight","mixed"]){
 let tot={n,capMode,runs:160,latentN:0,stockouts:0,naiveBias:0,mleBias:0,naiveDemandSE:0,mleDemandSE:0,naiveSalesSE:0,mleSalesSE:0,rawNaiveSalesSE:0,rawMLESalesSE:0,naiveWinsRawSales:0,mleWinsLatent:0,boundaryFits:0};
 function cap(g){return capMode==="ample"?40:capMode==="moderate"?[4,10][g]:capMode==="tight"?[2,5][g]:u()<.35?40:[2,5][g]}
 for(let rep=0;rep<160;rep++){
 let train=[[],[]];for(let t=0;t<n;t++){let g=(t%7>=5?1:0),c=cap(g),d=pois([3,12][g]);train[g].push([Math.min(d,c),c])}
 let naive=train.map(r=>r.reduce((v,x)=>v+x[0],0)/r.length),fits=train.map(r=>{let h=summaries(r),f=fit(h);ck(ll(f,h)>=ll(Math.max(.001,Math.min(40,r.reduce((v,x)=>v+x[0],0)/r.length)),h)-1e-9);if(f>.00100001&&f<39.999999){ck(Math.abs(score(f,h))<1e-6)}else {tot.boundaryFits++;ck(f<.002?score(f,h)<=1e-7:score(f,h)>=-1e-7)}return f});
 let proxy=[new Map(),new Map()];for(let g=0;g<2;g++)for(let c of [2,4,5,10,40])proxy[g].set(c,[salesMean(naive[g],c),salesMean(fits[g],c)]);
 let dn=0,dm=0,sn=0,sm=0;
 for(let t=0;t<140;t++){let g=t%7>=5?1:0,c=cap(g),d=pois([3,12][g]),y=Math.min(d,c);let [ns,ms]=proxy[g].get(c);ck(y<=d&&y<=c&&y>=0);ck(ns<=c+1e-9&&ms<=c+1e-9);tot.latentN++;tot.stockouts+=d>c;tot.naiveBias+=naive[g]-[3,12][g];tot.mleBias+=fits[g]-[3,12][g];dn+=(naive[g]-d)**2;dm+=(fits[g]-d)**2;sn+=(naive[g]-y)**2;sm+=(fits[g]-y)**2;tot.naiveSalesSE+=(ns-y)**2;tot.mleSalesSE+=(ms-y)**2;}
 tot.naiveDemandSE+=dn;tot.mleDemandSE+=dm;tot.rawNaiveSalesSE+=sn;tot.rawMLESalesSE+=sm;tot.naiveWinsRawSales+=sn<sm;tot.mleWinsLatent+=dm<dn;
 }
 out.push(tot);
}
return {checks,oracle,out}
}
const first=study(),second=study();
if(JSON.stringify(first)!==JSON.stringify(second))throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
```
