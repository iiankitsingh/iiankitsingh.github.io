# Importance-weighted proportions: effective sample size and finite-sample confidence coverage

**Independent statistical experiment, December 31, 2026.** All outcomes are synthetic Bernoulli variables. No personal or clinical data, package bug, or upstream contribution is claimed.

## Question

Can a familiar weight-based effective sample size (ESS) be substituted for sample count when constructing a confidence interval for a weighted binary proportion? Investigate a simple setting with a known two-stratum target population and a sample that underrepresents one stratum.

The target has equal stratum proportions, conditional event probabilities p0 and p1, and true marginal proportion (p0+p1)/2. Each observation belongs to stratum 1 with sample probability q, otherwise stratum 0. The known importance weights are 0.5/q and 0.5/(1-q). Because q may be small, the sample can omit one stratum entirely.

## Design and independent controls

For each combination of n = 20, 50, 100; q = .02, .05, .20, .50; and six event-probability pairs, exhaustively enumerate the joint distribution of stratum count M and conditional successes K0, K1:

- M follows Binomial(n,q).
- Conditional on M, K0 follows Binomial(n-M,p0) and K1 follows Binomial(M,p1), independently.

No Monte Carlo error is involved in this probability enumeration, but ordinary floating-point numerical error remains. The experiment evaluates 4,849,152 count states across 72 configurations, in hosted V8 ECMAScript Number arithmetic. Two full runs were identical, each with 1,248,802 checks: normalized binomial mass and binomial means, Clopper–Pearson tail inversion and interval bounds, equal-weight reductions, ESS bounds, exact unconditional mean of the unweighted estimator, unbiased Horvitz–Thompson total, probability of absent strata, and at least nominal coverage of the conservative stratified method.

The intervals all target the same marginal proportion:

- **Ordinary**: unweighted Wald interval.
- **ESS**: self-normalized weighted proportion mu, estimated variance mu(1-mu)/ESS, ESS = (sum w)^2/sum(w^2).
- **Sandwich**: self-normalized weighted proportion, empirical weighted squared residuals sum(w_i^2 (Y_i-mu)^2)/(sum w)^2, multiplied by n/(n-1).
- **Stratified exact**: a two-sided 97.5% Clopper–Pearson interval separately for each stratum, then average their lower and upper endpoints using the known target fractions. An unobserved stratum uses [0,1]. The union bound gives at least 95% joint coverage for the true marginal proportion under the model. This is conservative and not the shortest possible interval.

All reported widths clip endpoints to [0,1]; inclusion at boundaries is allowed.

## Selected probability-weighted results

| n | q | p0, p1 | Mean ESS | Missing stratum | Ordinary coverage | ESS coverage | Sandwich coverage | Stratified exact coverage |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | 0.05 | 0.5, 0.05 | 13.24 | 7.69% | 16.974% | 91.671% | 84.755% | 99.876% |
| 100 | 0.02 | 0.1, 0.9 | 20.56 | 13.26% | 0.000% | 82.870% | 77.058% | 99.967% |
| 100 | 0.05 | 0.05, 0.5 | 20.58 | 0.59% | 0.003% | 85.327% | 88.328% | 99.900% |
| 100 | 0.5 | 0.01, 0.01 | 100.00 | 0.00% | 63.343% | 63.343% | 63.343% | 99.919% |

Minimum coverage over all 72 configurations: ordinary 7.493e-12%, ESS 17.933%, sandwich 8.204%, stratified exact 99.608%.

In n=100, q=.02, p0=.1, p1=.9, the sample misses the rare stratum with probability 13.26%. The self-normalized weighted estimator has bias -0.05278 and RMSE 0.20081. ESS and sandwich interval mean widths are 0.56836 and 0.54950, yet coverage remains only 82.87% and 77.06%, respectively. The stratified exact interval is actually narrower on average in this particular configuration (0.51887), while covering 99.97%. In other configurations its conservatism can make it substantially wider. At q=.5, p0=p1=.01, ordinary and ESS coverage coincide at 63.34% despite perfectly balanced weights, illustrating the separate rare-outcome/normal-approximation problem.

## Limits and interpretation

A single weight-distribution ESS cannot guarantee confidence coverage. Important weaknesses include absent strata, highly unequal weights, bias of self-normalized ratios, and extremely rare binary outcomes. Known target fractions and clean stratum labels permit a conservative stratified construction here. In realistic studies the target fractions or propensity scores may be estimated, stratum labels imperfect, samples dependent, or outcomes continuous; this simple binomial guarantee no longer automatically applies. Results are conditional on the stated model and grid, not evidence of superiority for all importance sampling or optimal interval length.

Context: [NIST exact binomial confidence limits](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm) describes tail inversion; [Rethinking the Effective Sample Size](https://arxiv.org/abs/1809.04129) discusses limitations of common ESS approximations. The experiment is independently implemented; no third-party code or package behavior is tested.

## Replay

Save as ess-coverage.js and run in a modern ECMAScript runtime. It prints every configuration and throws if the mathematical checks fail. Run twice and compare JSON output.

```js
function run(){
const ns=[20,50,100], qs=[.02,.05,.2,.5], scenarios=[[.1,.9],[.05,.5],[.5,.05],[.5,.5],[.01,.01],[.2,.2]], z=1.959963984540054, alpha=.0125;
let checks=0,states=0;function check(x,m){checks++;if(!x)throw Error(m)}
const C=[[1]];for(let n=1;n<=100;n++){const a=[1];for(let k=1;k<n;k++)a.push(C[n-1][k-1]+C[n-1][k]);a.push(1);C.push(a)}
function mass(n,k,p){return C[n][k]*p**k*(1-p)**(n-k)}
function pmf(n,p){const a=C[n].map((_,k)=>mass(n,k,p));check(Math.abs(a.reduce((s,x)=>s+x,0)-1)<1e-12,"mass sum");check(Math.abs(a.reduce((s,x,k)=>s+k*x,0)-n*p)<1e-10,"mass mean");return a}
function tail(n,k,p,upper){let s=0;for(let i=upper?k:0;i<=(upper?n:k);i++)s+=mass(n,i,p);return s}
function cp(n,k){if(n===0)return [0,1];let lo=0,hi=1;
if(k>0){let a=0,b=1;for(let j=0;j<45;j++){let m=(a+b)/2;if(tail(n,k,m,true)<alpha)a=m;else b=m}lo=(a+b)/2;check(Math.abs(tail(n,k,lo,true)-alpha)<5e-11,"lower tail")}
if(k<n){let a=0,b=1;for(let j=0;j<45;j++){let m=(a+b)/2;if(tail(n,k,m,false)>alpha)a=m;else b=m}hi=(a+b)/2;check(Math.abs(tail(n,k,hi,false)-alpha)<5e-11,"upper tail")}
check(lo<=k/n&&k/n<=hi,"bounds");return [lo,hi]}
const intervals=C.map((row,n)=>row.map((_,k)=>cp(n,k)));
const results=[];
for(const n of ns)for(const q of qs)for(const [p0,p1] of scenarios){
const truth=(p0+p1)/2, w0=.5/(1-q),w1=.5/q, a=pmf(n,q);
let tot=0,mean=0,sqerr=0,ht=0,unweighted=0,empty=0,meanESS=0;
const methods=["ordinary","ess","sandwich","stratified-exact"], cov=Object.fromEntries(methods.map(m=>[m,0])),width=Object.fromEntries(methods.map(m=>[m,0]));
for(let m=0;m<=n;m++){const n0=n-m,pA=pmf(n0,p0),pB=pmf(m,p1);
const sw=w0*n0+w1*m, sw2=w0*w0*n0+w1*w1*m, ess=sw*sw/sw2;check(ess>=1-1e-10&&ess<=n+1e-10,"ESS range");
for(let k0=0;k0<=n0;k0++)for(let k1=0;k1<=m;k1++){
const prob=a[m]*pA[k0]*pB[k1], mu=(w0*k0+w1*k1)/sw, raw=(k0+k1)/n, residual=w0*w0*(k0*(1-mu)**2+(n0-k0)*mu*mu)+w1*w1*(k1*(1-mu)**2+(m-k1)*mu*mu);
const sOrd=Math.sqrt(raw*(1-raw)/n),sEss=Math.sqrt(mu*(1-mu)/ess),sSand=Math.sqrt(n/(n-1)*residual/(sw*sw));
const i0=intervals[n0][k0],i1=intervals[m][k1];
const I=[[raw-z*sOrd,raw+z*sOrd],[mu-z*sEss,mu+z*sEss],[mu-z*sSand,mu+z*sSand],[(i0[0]+i1[0])/2,(i0[1]+i1[1])/2]];
if(q===.5)check(Math.abs(mu-raw)<1e-13&&Math.abs(sEss-sOrd)<1e-13,"equal weights");
states++;tot+=prob;mean+=prob*mu;sqerr+=prob*(mu-truth)**2;ht+=prob*(w0*k0+w1*k1)/n;unweighted+=prob*raw;empty+=prob*(m===0||n0===0);meanESS+=prob*ess;
for(let j=0;j<methods.length;j++){let l=Math.max(0,I[j][0]),h=Math.min(1,I[j][1]);cov[methods[j]]+=prob*(l-1e-13<=truth&&truth<=h+1e-13);width[methods[j]]+=prob*(h-l);}
}}
check(Math.abs(tot-1)<1e-10,"joint total");check(Math.abs(ht-truth)<1e-10,"HT unbiased");check(Math.abs(unweighted-((1-q)*p0+q*p1))<1e-10,"raw mean");check(Math.abs(empty-((1-q)**n+q**n))<1e-10,"empty stratum");check(cov["stratified-exact"]>=.95-1e-10,"exact combined coverage");
results.push({n,q,p0,p1,truth,bias:mean-truth,rmse:Math.sqrt(sqerr),meanESS,empty,cov,width});
}
return {states,checks,results};}

console.log(JSON.stringify(run(),null,2));
```
