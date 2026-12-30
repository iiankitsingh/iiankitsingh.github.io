# Scott histogram threshold: independent scaling of data and explicit domains

**Independent follow-up experiment, December 31, 2026.** Related to existing [D3-array #316](https://github.com/d3/d3-array/issues/316) and [PR #317](https://github.com/d3/d3-array/pull/317), both by other contributors. The PR remains open at the time of this check. This is not a submitted patch, a claim of co-authorship, or an upstream merge.

## Focus

The [previous pinned comparison](d3-scott-threshold-explicit-domain-audit.md) found that scaling both sample deviations and the domain by the domain magnitude works on the default extent, but can fail when an explicitly supplied domain has a very different scale from the data. This follow-up explores a local experimental alternative that normalizes the data and domain independently, centers the scaled data before evaluating deviation, and combines their powers of two after calculating the dimensionless ratio.

Baseline: [24c015e](https://github.com/d3/d3-array/commit/24c015e4d894ee44af6cf6a2cc9e300b1885b0d9). Existing PR comparison: [e250cbd](https://github.com/d3/d3-array/pull/317/commits/e250cbd3634be49f6e52dadcf766c9fff88ab5d8). Actual pinned count, variance, deviation and threshold source routines were retrieved and evaluated in a hosted V8 environment, adapting only import/export wiring. The new experimental algorithm is independent and is not a proposed upstream API change.

## Oracle and evaluation

Decode every finite binary64 input as an exact signed integer significand and power of two using DataView. Align exponents with BigInt, compute the exact variance numerator n*sum(x^2) - sum(x)^2 (before dividing by n(n-1)), and compute the exact difference of the domain endpoints. Normalize the large integers only when forming the reference standard deviation and ratio. The oracle uses separate, chunked power-of-two multiplication, whereas the alternative explicitly normalizes the dimensionless ratio and exponent. Cross-check the oracle against small-integer moments and the two-point analytic identity.

The grid includes scaled small integers, explicitly wider/narrower domains, near-equal data with common offsets, missing values/numeric string coercion, and subnormal/maximum-finite controls. Positive nonzero ratios that underflow are counted as one; true zero-width domain with nonzero variation is counted as zero (matching baseline arithmetic); zero deviation uses the existing fallback one. Reference counts below 1e12 must match exactly, large finite counts within 1e-12 relative error, and overflow must return Infinity. No histogram allocation is performed.

| Regime | Total | Finite reference | Baseline matches | Pinned PR matches | Experimental matches |
|---|---:|---:|---:|---:|---:|
| extent | 840 | 840 | 390 | 840 | 840 |
| explicit:matched | 840 | 840 | 600 | 840 | 840 |
| explicit:wide | 2520 | 1560 | 1080 | 720 | 2520 |
| common-offset | 840 | 840 | 390 | 840 | 840 |
| common-offset-wide | 840 | 840 | 24 | 56 | 840 |
| missing/coercion | 840 | 840 | 366 | 840 | 840 |
| explicit:narrow | 2520 | 2520 | 1080 | 1680 | 2520 |
| extreme controls | 54 | 48 | 36 | 41 | 54 |
| Total | 9294 | 8328 | 3966 | 5857 | 9294 |

All 9,294 comparisons matched the experimental algorithm. Two runs independently returned identical result objects, including 10,136 assertions each. The successful existing PR extent behavior is preserved on the tested grid. The alternative specifically corrected the extremely wide and narrow explicit domain results and the numerically difficult common-offset wide domain case. The baseline and pinned PR counts above include matching mathematically overflowing scalar counts; 966 such cases are not usable histogram sizes.

For [1,2,3,4], with upper domain endpoint 2^-700 and lower endpoint zero, the pinned PR returns zero; the exact reference and alternative give one. With upper endpoint 2^700, the pinned PR gives one and the reference/alternative both give approximately 1.8532492233649802e210. This last result is a scalar boundary check only.

## Engineering limits

This proof of concept allocates a filtered numeric array; an upstream solution might avoid the extra storage and address D3's iterable, coercion and nonfinite contracts more carefully. Only finite retained numeric arrays and the listed missing-value controls were validated. Full repository tests, performance, arbitrary iterators, pathological near-integer ceil transitions, nonfinite endpoints, and histogram allocation behavior were not validated. Overflow handling is mathematical only, not a proposed operational count policy. An upstream contributor should discuss scope with the existing PR author/maintainer before making any competing implementation.

## Replay

Use local checkouts pinned to the two revisions above. Adjust import paths as appropriate. The following standalone script imports the actual baseline and PR functions and the original deviation implementation; run twice and compare outputs.

```js
import original from './base/src/threshold/scott.js';
import proposed from './candidate/src/threshold/scott.js';
import deviation from './base/src/deviation.js';
function powRatio(x,e){if(x===0)return 0;if(!Number.isFinite(x))return x;
 const a=Math.floor(Math.log2(x)),m=x/2**a,b=a+e;
 if(b>1023)return Infinity;if(b<-1074)return 0;return m*2**b;}
function experimental(values,min,max){
 const valid=values.filter(x=>x!=null&&!Number.isNaN(+x)).map(Number);
 if(valid.length<2)return 1;
 if(!valid.every(Number.isFinite)||!Number.isFinite(min)||!Number.isFinite(max)||min>max)return original(values,min,max);
 let mag=0;for(const x of valid)mag=Math.max(mag,Math.abs(x));if(mag===0)return 1;
 const a=Math.min(1023,Math.floor(Math.log2(mag))),scale=2**a,center=valid[0]/scale;
 const d=deviation(valid,v=>v/scale-center);
 if(!d)return 1;if(min===max)return 0;
 const b=Math.min(1023,Math.floor(Math.log2(Math.max(Math.abs(min),Math.abs(max))))),domScale=2**b;
 const ratio=(max/domScale-min/domScale)*Math.cbrt(valid.length)/(3.49*d);
 return Math.max(1,Math.ceil(powRatio(ratio,b-a)));
}
const dv=new DataView(new ArrayBuffer(8));
function dyadic(x){dv.setFloat64(0,x,false);let t=dv.getBigUint64(0,false),neg=t>>63n,ex=Number(t>>52n&2047n),f=t&((1n<<52n)-1n);
 if(ex===0)return [neg?-f:f,-1074];let m=(1n<<52n)+f;return [neg?-m:m,ex-1075]}
function align(vals){const parts=vals.map(dyadic),e=Math.min(...parts.map(a=>a[1]));return {e,int:parts.map(([i,p])=>i<<BigInt(p-e))}}
function normalize(b,e){if(b===0n)return [0,0];let bits=b.toString(2).length,shift=Math.max(0,bits-53);return [Number(b>>BigInt(shift))/2**(bits-1-shift),e+bits-1]}
function oracle(values,lo,hi){
 let v=values.filter(x=>x!=null&&!Number.isNaN(+x)).map(Number),n=v.length;if(n<2)return 1;
 const d=align(v);let sx=0n,sq=0n;for(const x of d.int){sx+=x;sq+=x*x};let num=BigInt(n)*sq-sx*sx;
 if(!num)return 1;if(lo===hi)return 0;
 const [vm,ve]=normalize(num,2*d.e), p=Math.floor(ve/2);
 const stdM=Math.sqrt(vm*2**(ve-2*p)/(n*(n-1)));
 const domain=align([lo,hi]),[rm,re]=normalize(domain.int[1]-domain.int[0],domain.e);
 let ratio=rm*Math.cbrt(n)/(3.49*stdM),power=re-p;while(power>1023){ratio*=2**1023;power-=1023;}while(power<-1022){ratio*=2**-1022;power+=1022;}return Math.max(1,Math.ceil(ratio*2**power));
}
function run(){
 let seed=0x91a2713,cases=0,checks=0,stats={},bad=[];
 const u=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32};
 const exp=[-1000,-700,-350,0,350,700,1000];
 function check(x,msg){checks++;if(!x)throw Error(msg)}
 function good(x,y){return y===Infinity?x===Infinity:Number.isFinite(x)&&(y<1e12?x===y:Math.abs(x/y-1)<1e-12);}
 function test(vals,lo,hi,group){const ref=oracle(vals,lo,hi),a=original(vals,lo,hi),b=proposed(vals,lo,hi),c=experimental(vals,lo,hi);
 const s=stats[group]??={n:0,base:0,pr:0,candidate:0,finite:0};s.n++;s.base+=+good(a,ref);s.pr+=+good(b,ref);s.candidate+=+good(c,ref);s.finite+=+Number.isFinite(ref);cases++;
 if(!good(c,ref)&&bad.length<10)bad.push({group,vals,lo,hi,ref,c,base:a,pr:b});
 check(c>=0||c===Infinity,"nonnegative");
 // Check oracle against an exact independent identity for two finite distinct points:
 // sample deviation = |difference|/sqrt(2), with their extent as the domain.
 if(vals.length===2&&vals[0]!==vals[1]&&lo===Math.min(...vals)&&hi===Math.max(...vals))check(ref===Math.ceil(Math.cbrt(2)*Math.sqrt(2)/3.49),"two-point identity");
 }
 for(const n of [4,8,16,32,64])for(let rep=0;rep<24;rep++){
 const unit=Array.from({length:n},()=>Math.floor(u()*31)-15);if(unit.every(x=>x===unit[0]))unit[n-1]++;
 for(const a of exp){
 const vals=unit.map(x=>x*2**a);test(vals,Math.min(...vals),Math.max(...vals),"extent");
 // Small-integer oracle independent cross-check for the unit-scale extent.
 const sx=unit.reduce((s,x)=>s+x,0),sq=unit.reduce((s,x)=>s+x*x,0);
 check(oracle(unit,Math.min(...unit),Math.max(...unit))===Math.ceil((Math.max(...unit)-Math.min(...unit))*Math.cbrt(n)/(3.49*Math.sqrt((n*sq-sx*sx)/(n*(n-1))))),"integer oracle");
 for(const b of exp)test(vals,0,2**b,"explicit:"+(b>a?"wide":b<a?"narrow":"matched"));
 const offset=2**a,step=2**(a-48),near=unit.map(x=>offset+x*step);
 test(near,Math.min(...near),Math.max(...near),"common-offset");
 test(near,0,offset,"common-offset-wide");
 const missing=[...vals,null,NaN,String(vals[0])];test(missing,Math.min(...vals),Math.max(...vals),"missing/coercion");
 }}
 const hard=[[Number.MIN_VALUE,2*Number.MIN_VALUE],[0,Number.MIN_VALUE,3*Number.MIN_VALUE],[Number.MAX_VALUE,-Number.MAX_VALUE],[Number.MAX_VALUE,Number.MAX_VALUE/2,0],[-Number.MAX_VALUE,Number.MIN_VALUE,Number.MAX_VALUE],[1,1,1],[0,0,0],[0,1,2,3],[-1,-2,-3,-4]];
 for(const v of hard){test(v,Math.min(...v),Math.max(...v),"extreme controls");for(const h of [Number.MIN_VALUE,2**-700,1,2**700,Number.MAX_VALUE])test(v,0,h,"extreme controls")}
 return {cases,checks,stats,bad,control:[2**-700,2**700].map(h=>({h,base:original([1,2,3,4],0,h),pr:proposed([1,2,3,4],0,h),candidate:experimental([1,2,3,4],0,h),oracle:oracle([1,2,3,4],0,h)}))};
}

console.log(JSON.stringify(run(),null,2));
```
