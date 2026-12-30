# Weighted mixture log-density stability under extreme component scales

**Independent numerical study, December 31, 2026.** Synthetic arithmetic experiment, not a bug report, upstream submission, or evaluation of a current SciPy build.

## Question and method

For nonnegative unnormalized weights w_i and positive component densities f_i, the mixture density is sum(w_i f_i) / sum(w_i). Shifting only the likelihoods may be insufficient: multiplication by tiny weights can still lose precision or underflow. Four base-2 implementations are compared against an independent exact-integer oracle:

1. Direct density-space multiplication and summation (zero-weight terms omitted).
2. Shift all likelihoods by their maximum before weighting, including the maximum of zero-weight components.
3. Shift only active likelihoods before weighting.
4. Combine log-weights and log-likelihoods, then shift by the maximum joint log-score.

Binary exponent fixtures make every positive input an exact power of two mathematically. The oracle sums integer powers of two using arbitrary-precision BigInt after aligning to the smallest exponent, then converts only the leading 53 bits of the exact sum to a binary logarithm. Normalized density and log responsibilities are compared against this oracle. The denominator uses stable log-summation in all four implementations to isolate numerator failure. No data, external packages, or services are needed. Runtime: hosted V8 JavaScript, IEEE-754 binary64 Number and BigInt.

The full grid contains **5400 mixtures**, 97395 active components, nine common exponents (−2000 to +2000), five component counts, six weight/likelihood patterns, twenty fixed-seed replicates per combination. Zero weights are −Infinity in log space. The tolerance is 1e-9 absolute log2 units.

## Results

| Numerator method | Matched / 5400 | Nonfinite | Wrong finite | Maximum finite absolute log2 error |
|---|---:|---:|---:|---:|
| raw | 2411 | 2932 | 57 | 4.43941e-2 |
| likelihood-all | 4422 | 914 | 64 | 8.10572e-1 |
| likelihood-active | 5336 | 0 | 64 | 8.10572e-1 |
| joint | 5400 | 0 | 0 | 9.09495e-13 |

The joint-score shift matched the oracle on every mixture and every active log-responsibility vector. It passed probability-sum, common-offset, permutation and log-sum-bound checks. Two separate executions produced identical result objects, each with **32400 assertions**. The unweighted likelihood maximum caused 900/900 failures in the zero-max pattern when the maximum component had exactly zero weight. Excluding those components fixed that pattern, but did not eliminate errors in the wider grid.

Concrete illustration: two weights each equal to 2^-1074, and densities 1 and 1/2. The true normalized density is 3/4, so log2 density is approximately -0.4150374993. Direct or likelihood-only shifting rounds the smaller product to zero and yields -1. Joint score calculation preserves the ratio. A zero-weight component with log2 density 0 and an active component with log2 density -1200 gives -1200 mathematically; shifting on the inactive maximum yields -Infinity.

## Scope and implications

Normalize joint log-scores for posterior responsibilities and weighted mixture density, rather than materializing tiny probabilities before taking a logarithm. Store and consume native log weights when possible. The finite exponent grid is not an accuracy guarantee for arbitrary nonintegral log inputs, signed weights, all-zero weights, nonfinite active likelihoods, or gradients; cancellation in log-score addition or subtraction can still matter at much larger scales. Real library implementations may use different, already-stable algorithms. No upstream defect or novelty is claimed.

Source context: [SciPy logsumexp documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html) describes stable evaluation of logarithmic exponential sums; [SciPy log_softmax documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html) discusses preserving log probabilities instead of logging already saturated softmax results. These are references, not implementations imported in this study.

## Replay

Save this JavaScript as a file and run with a BigInt-capable ECMAScript runtime such as Node. The script prints the deterministic result and throws if any joint-score control fails. Run twice and compare outputs.

```js
function study(){
let seed=0x31b77a99;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32};
const sum=a=>a.reduce((s,x)=>s+x,0), logs=a=>Math.log2(sum(a.map(x=>2**x)));
function exact(exps){const v=exps.filter(Number.isFinite);if(!v.length)throw Error("zero mass");const e=Math.min(...v);let S=0n;for(const x of v)S+=1n<<BigInt(x-e);const bits=S.toString(2).length,shift=Math.max(0,bits-53);return Math.log2(Number(S>>BigInt(shift)))+shift+e;}
function stable(a){const m=Math.max(...a);return m+logs(a.map(x=>x-m));}
function calc(w,l,method){const active=w.map((x,i)=>[x,l[i]]).filter(x=>Number.isFinite(x[0])),den=stable(active.map(x=>x[0]));let joint=active.map(([x,y])=>x+y),m,logmass;
if(method==="raw")logmass=Math.log2(sum(active.map(([x,y])=>(2**x)*(2**y))));
if(method==="likelihood-all"){m=Math.max(...l);logmass=m+Math.log2(sum(active.map(([x,y])=>(2**x)*2**(y-m))));}
if(method==="likelihood-active"){m=Math.max(...active.map(x=>x[1]));logmass=m+Math.log2(sum(active.map(([x,y])=>(2**x)*2**(y-m))));}
if(method==="joint")logmass=stable(joint);
return [logmass-den,joint.map(x=>x-logmass),logmass];}
const methods=["raw","likelihood-all","likelihood-active","joint"], stats={},examples={};let checks=0,cases=0,components=0;
function check(p,msg){checks++;if(!p)throw Error(msg)}
for(const offset of [-2000,-1100,-750,-100,0,100,750,1100,2000])for(const n of [2,4,8,16,64])for(const mode of ["uniform","zero-max","opposed","peaked","balanced","random"])for(let rep=0;rep<20;rep++){
let w=[],l=[];for(let i=0;i<n;i++){let we,le;
if(mode==="uniform"){we=0;le=-Math.floor(rng()*201)}
if(mode==="zero-max"){we=i===0?-Infinity:-Math.floor(rng()*101);le=i===0?0:-1100-Math.floor(rng()*201)}
if(mode==="opposed"){we=i===0?-1074:0;le=i===0?0:-1200-Math.floor(rng()*301)}
if(mode==="peaked"){we=i===0?0:-Math.floor(rng()*1075);le=i===0?-1400:-Math.floor(rng()*501)}
if(mode==="balanced"){we=-Math.floor(rng()*1075);le=-we-50+Math.floor(rng()*101)}
if(mode==="random"){we=i!==0&&rng()<.2?-Infinity:-Math.floor(rng()*1075);le=-Math.floor(rng()*1601)}
w.push(we);l.push(le+offset);}
const joint=w.map((x,i)=>x+l[i]).filter(Number.isFinite);const exactMass=exact(joint),den=exact(w),ref=exactMass-den,resp=joint.map(x=>x-exactMass);cases++;components+=joint.length;
for(const method of methods){const [v,r,m]=calc(w,l,method),err=Math.abs(v-ref),finite=Number.isFinite(v),ok=finite&&err<1e-9,rr=r.every((x,i)=>Number.isFinite(x)&&Math.abs(x-resp[i])<1e-9);const key=method,group=method+"/"+mode;
for(const k of [key,group]){const s=stats[k]??={n:0,ok:0,nonfinite:0,wrongFinite:0,responsibilitiesOk:0,maxFiniteErr:0};s.n++;s.ok+=+ok;s.nonfinite+=+!finite;s.wrongFinite+=+(finite&&!ok);s.responsibilitiesOk+=+rr;if(finite)s.maxFiniteErr=Math.max(s.maxFiniteErr,err);}
if(method==="joint"){check(ok,"joint mass");check(rr,"joint responsibilities");check(Math.abs(sum(r.map(x=>2**x))-1)<1e-10,"normalized");check(Math.abs(calc(w,l.map(x=>x+31),method)[0]-v-31)<1e-9,"translation");check(Math.abs(calc([...w].reverse(),[...l].reverse(),method)[0]-v)<1e-9,"permutation");check(m>=Math.max(...joint)-1e-9&&m<=Math.max(...joint)+Math.log2(joint.length)+1e-9,"bounds");}
if(!ok&&!examples[method+"/"+mode])examples[method+"/"+mode]={offset,n,w,l,ref,value:String(v)};
}}
const examples2=[{w:[0,-1074],l:[-1200,0]},{w:[-Infinity,0],l:[0,-1200]},{w:[0,0],l:[-2000,-2001]}].map(({w,l})=>({w:w.map(String),l,ref:exact(w.map((x,i)=>x+l[i]))-exact(w),methods:Object.fromEntries(methods.map(m=>[m,String(calc(w,l,m)[0])]))}));
return {cases,components,checks,stats,examples2};}

console.log(JSON.stringify(study(), null, 2));
```
