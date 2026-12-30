# Stable upper tails for heterogeneous Bernoulli sums

Independent numerical validation, 31 December 2026. The experiment compares transparent local arithmetic with exact dyadic references. It is not a test or diagnosis of SciPy's current implementation.

## Problem

For independent Bernoulli variables with differing success probabilities, the sum X has a Poisson-binomial distribution. A common calculation of P(X>=k) subtracts the lower cumulative probability from one. When the lower cumulative probability is close to one, subtractive cancellation can lose the entire tail or produce a negative result due to earlier roundoff. Summing the upper probability masses directly avoids that subtraction, but must still be checked for underflow and accumulated error.

## Design

Five sizes (8,16,32,64,96), six probability profiles, 24 independent seeded fixtures per cell (720 total). Each success probability is an exact dyadic integer multiple of 1/1024. Profiles span very small probabilities, low probabilities, balanced, mixed near-zero/mid/near-one, near-one, and degenerate mixtures including zero and one.

Compute exact integer polynomial coefficients by multiplying factors (1024-a_i)+a_i*z with BigInt. The common denominator is 2^(10*n), at most 2^960, within finite binary64 range before division. For binary64 comparisons, convert the exact tail numerator to Number and divide by that power of two; the reference itself is exact rational before conversion. Also compare all coefficients for n=8 against independent exhaustive enumeration of all 256 outcomes, and check exact normalization and first moments.

Compare standard float mass recursion, direct nonnegative summation of upper masses (both original and reversed probability order), and subtraction 1 - sum(masses below k). Evaluate every threshold k=0,...,n+1. No logarithm recursions, asymptotic approximations, external libraries, or protected data. Deterministic ECMAScript V8 runs twice with identical serialized results.

## Results

For the 22,909 strictly interior probabilities (excluding exact zero and one):

| Exact tail probability | Queries | Subtraction >1% relative error | Subtraction nonpositive | Subtraction negative | Maximum direct relative error | Maximum subtraction relative error |
|---|---:|---:|---:|---:|---:|---:|
| 1e-8..1 | 11,521 | 0 | 0 | 0 | 1.181e-15 | 5.498e-8 |
| 1e-16..1e-8 | 2,347 | 499 | 41 | 14 | 1.018e-15 | 6.929e+0 |
| 1e-100..1e-16 | 7,369 | 7,369 | 4,575 | 1,890 | 1.628e-15 | 4.009e+84 |
| &lt;1e-100 | 1,672 | 1,672 | 1,082 | 614 | 1.243e-15 | 7.414e+227 |

A particularly extreme n=96 fixture with rare probabilities and threshold k=96 had exact reference 2.9950421844e-244, direct upper sum 2.9950421844e-244, and naive complement -2.2204460493e-16. The direct recursion remained accurate to approximately 1.63e-15 relative error over this finite grid; the complement failed every tested strictly interior tail below 1e-16. Clamping the negative complement to zero would not restore the actual positive tail.

The results are not a guarantee for arbitrary sizes or probabilities. The chosen grid deliberately keeps all nonzero reference tails within binary64 representability; the minimum strictly positive interior tail observed was 2.995042e-244. Underflow and more extreme scales may require scaled/log-space methods or higher precision.

## Validation

101,088 successful assertions per run, 32,544 tail queries overall, including 1,296 exact enumeration coefficient comparisons, exact integer normalization and first moments, float normalization, direct/reversed tail accuracy and probability bounds. Two complete repeat runs agreed exactly. These assertions are deterministic mathematical comparisons, not independent statistical observations.

For production probability calculations, choose a documented survival-function method suitable for the desired tail and numerical range. Independently validate especially small probabilities; avoid relying on 1-CDF when the result is near machine precision. This experiment does not benchmark FFT-based methods or claim that external implementations exhibit the illustrative failure.

Reference: [SciPy poisson_binom documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson_binom.html), including the survival-function interface.

## Reproduction

```javascript
function study(){
let seed=375991,checks=0;const D=1024;
function rng(){seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return (seed>>>0)/4294967296}
function ck(c){if(!c)throw Error("assert "+checks);checks++}
function exact(a){let v=[1n];for(let x of a){let t=Array(v.length+1).fill(0n);for(let k=0;k<v.length;k++){t[k]+=v[k]*BigInt(D-x);t[k+1]+=v[k]*BigInt(x)}v=t}return v}
function approx(a){let v=[1];for(let x of a){let p=x/D,t=Array(v.length+1).fill(0);for(let k=0;k<v.length;k++){t[k]+=v[k]*(1-p);t[k+1]+=v[k]*p}v=t}return v}
function range(a,k){return a.slice(k).reduce((s,x)=>s+x,0)}
function exactRange(a,k){return a.slice(k).reduce((s,x)=>s+x,0n)}
const profiles=["rare","low","balanced","mixed","near-one","degenerate"];
let stats={},fixtures=0,queries=0,enumChecks=0,minPositive=1,worst=null;
for(let n of [8,16,32,64,96])for(let name of profiles)for(let r=0;r<24;r++){
 let a=Array.from({length:n},(_,j)=>{
 let u=rng();return name==="rare"?1+Math.floor(u*8):name==="low"?10+Math.floor(u*100):name==="balanced"?256+Math.floor(u*513):name==="near-one"?1016+Math.floor(u*8):name==="mixed"?(j%3===0?1+Math.floor(u*8):j%3===1?256+Math.floor(u*513):1016+Math.floor(u*8)):[0,1024,1,512,1023][Math.floor(u*5)]
 });
 let e=exact(a),v=approx(a),rev=approx(a.slice().reverse()),den=1n<<BigInt(10*n),fden=2**(10*n);
 ck(e.reduce((s,x)=>s+x,0n)===den);
 ck(e.reduce((s,x,j)=>s+x*BigInt(j),0n)*BigInt(D)===den*BigInt(a.reduce((s,x)=>s+x,0)));
 ck(Math.abs(v.reduce((s,x)=>s+x,0)-1)<1e-13);
 if(n===8){let brute=Array(n+1).fill(0n);for(let m=0;m<1<<n;m++){let w=1n,k=0;for(let j=0;j<n;j++){let on=(m>>j)&1;w*=BigInt(on?a[j]:D-a[j]);k+=on}brute[k]+=w}for(let j=0;j<=n;j++){ck(brute[j]===e[j]);enumChecks++}}
 for(let k=0;k<=n+1;k++){
  let num=exactRange(e,k),truth=Number(num)/fden,direct=range(v,k),back=range(rev,k),naive=1-v.slice(0,k).reduce((s,x)=>s+x,0);
  let tol=truth===0?0:5e-13*truth;ck(Math.abs(direct-truth)<=tol);ck(Math.abs(back-truth)<=tol);
  ck(direct>=0&&direct<=1+1e-13);queries++;
  if(truth===0||truth===1)continue;
  minPositive=Math.min(minPositive,truth);
  let bucket=truth<1e-100?"<1e-100":truth<1e-16?"1e-100..1e-16":truth<1e-8?"1e-16..1e-8":"1e-8..1",key=name+"|"+bucket;
  let o=stats[key]??={n:0,bad:0,nonpositive:0,negative:0,maxDirectRel:0,maxNaiveRel:0};
  let dr=Math.abs(direct-truth)/truth,nr=Math.abs(naive-truth)/truth;o.n++;o.bad+=nr>.01;o.nonpositive+=naive<=0;o.negative+=naive<0;o.maxDirectRel=Math.max(o.maxDirectRel,dr);o.maxNaiveRel=Math.max(o.maxNaiveRel,nr);
  if(!worst||nr>worst.relativeError)worst={n,name,k,truth,naive,direct,relativeError:nr};
 }
 fixtures++;
}
return {checks,fixtures,queries,enumChecks,minPositive,worst,stats}
}
const first=study(),second=study();
if(JSON.stringify(first)!==JSON.stringify(second))throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
```
