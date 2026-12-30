# PCA directional instability and the stability of an eigenspace

Independent reproducibility study, December 30, 2026. Synthetic covariance experiments, not a claim about a defect in a package or upstream contribution.

## Question

Principal components are sometimes interpreted as individually identifiable features. When leading population eigenvalues are equal or nearly equal, the estimated first direction can rotate considerably from one sample to another even when the span of the first two directions remains stable. Sign correction alone cannot resolve arbitrary rotations inside a repeated eigenspace.

## Design

Generate independent pairs of centered Gaussian samples in three dimensions with diagonal population covariance diag(2+gap, 2, third). Sample sizes 50, 200, 1,000; internal gaps 0, 0.02, 0.2, 0.8; third eigenvalue 0.25 (well-separated plane) or 1.95 (weakly-separated plane). Each of the 24 configurations has 120 independent pairs, totaling 2,880 pairs and 5,760 sample covariance decompositions. Fit each independently with a symmetric Jacobi eigensolver in ECMAScript binary64 (V8). Xorshift32 with fixed seed and Box-Muller normal draws. Two complete executions gave identical serialized results.

Metrics:
- Sign-invariant first-direction angle using acos(abs(u dot v)), in degrees.
- Largest principal angle between the two estimated rank-two subspaces. In three dimensions, the other principal angle is zero and the largest equals the angle between their unit normals (third eigenvectors).
- Mean excess population reconstruction loss of the first fit, relative to the optimal rank-two population projector: (lambda1+lambda2) - trace(P_fit Sigma).
- Count of pairs where first-direction angle exceeds 30 degrees but plane angle is below 10 degrees (descriptive thresholds, not confidence intervals).

## Results

| n | Internal gap | Third eigenvalue | Mean first-vector angle (deg) | Mean plane angle (deg) | Mean excess loss | Large rotation/stable plane |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0 | 0.25 | 46.46 | 5.98 | 0.013293 | 73/120 |
| 50 | 0 | 1.95 | 57.03 | 59.48 | 0.031892 | 2/120 |
| 50 | 0.02 | 0.25 | 46.49 | 6.34 | 0.013362 | 69/120 |
| 50 | 0.02 | 1.95 | 57.84 | 58.56 | 0.038878 | 0/120 |
| 50 | 0.2 | 0.25 | 47.71 | 6.00 | 0.013913 | 72/120 |
| 50 | 0.2 | 1.95 | 54.86 | 56.22 | 0.070667 | 0/120 |
| 50 | 0.8 | 0.25 | 30.86 | 5.46 | 0.013362 | 46/120 |
| 50 | 0.8 | 1.95 | 42.51 | 50.26 | 0.121278 | 3/120 |
| 200 | 0 | 0.25 | 46.60 | 3.03 | 0.003305 | 85/120 |
| 200 | 0 | 1.95 | 55.93 | 55.25 | 0.030763 | 0/120 |
| 200 | 0.02 | 0.25 | 47.39 | 2.83 | 0.002897 | 82/120 |
| 200 | 0.02 | 1.95 | 58.29 | 57.25 | 0.036694 | 1/120 |
| 200 | 0.2 | 0.25 | 41.46 | 2.77 | 0.002332 | 75/120 |
| 200 | 0.2 | 1.95 | 50.26 | 49.84 | 0.054770 | 1/120 |
| 200 | 0.8 | 0.25 | 14.78 | 2.52 | 0.002405 | 12/120 |
| 200 | 0.8 | 1.95 | 24.44 | 46.39 | 0.057392 | 0/120 |
| 1000 | 0 | 0.25 | 45.06 | 1.45 | 0.000540 | 84/120 |
| 1000 | 0 | 1.95 | 57.49 | 54.68 | 0.027505 | 3/120 |
| 1000 | 0.02 | 0.25 | 45.58 | 1.28 | 0.000658 | 77/120 |
| 1000 | 0.02 | 1.95 | 54.63 | 59.00 | 0.030786 | 0/120 |
| 1000 | 0.2 | 0.25 | 24.02 | 1.19 | 0.000598 | 35/120 |
| 1000 | 0.2 | 1.95 | 34.22 | 50.42 | 0.036348 | 2/120 |
| 1000 | 0.8 | 0.25 | 6.00 | 1.20 | 0.000550 | 0/120 |
| 1000 | 0.8 | 1.95 | 9.23 | 42.78 | 0.025704 | 0/120 |

At n=1,000 and exactly repeated leading eigenvalues with third eigenvalue 0.25, the mean first-component angle is 45.06 degrees, while the mean plane angle is only 1.45 degrees; 84/120 pairs show a rotation larger than 30 degrees and plane angle below 10. At gap 0.8, those mean angles reduce to 6.00 and 1.20 degrees. The individual direction becomes better identified as the internal gap increases.

Crucial control: with third eigenvalue 1.95, even at n=1,000 and leading gap 0, the mean plane angle is 54.68 degrees. A small reconstruction penalty does not necessarily establish subspace stability either, because nearly equal eigenvalues make many directions similarly useful for reconstruction.

## Checks and limitations

132,840 assertions passed per execution (two matching executions), including eigensystem residuals, orthogonality, trace and determinant, the independent projector-difference identity norm(P-Q)_F = sqrt(2) sin(theta_max), and nonnegative bounded population reconstruction loss. Additionally, 360 rotated analytic covariance cases have known eigenvalues and eigenspaces; these are included in the assertion total. There is no claim that the small custom solver is a replacement for production LAPACK or that these results represent real datasets. The sample pairs within a configuration are independent simulations under the stated model, not 132,840 independent statistical observations.

For repeated or nearly repeated components, report eigenvalue gaps, subspace-level comparisons and reconstruction performance instead of presenting arbitrary loading rotations as physical changes. When the gap separating the selected subspace from the remainder is also small, treat the selected dimension or basis as uncertain. Rotation-invariant comparisons do not fix that ambiguity. This is consistent with eigenspace perturbation theory, not a numerical accuracy audit of SciPy.

References:
- [Yu, Wang and Samworth, A useful variant of the Davis–Kahan theorem for statisticians](https://arxiv.org/abs/1405.0680)
- [SciPy principal subspace angles documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html)

## Reproduction

```javascript
function study(){
let seed=30267011;
const u=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return ((seed>>>0)+0.5)/4294967296};
const norm=()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u());
const I=()=>[[1,0,0],[0,1,0],[0,0,1]];
const dot=(x,y)=>x.reduce((a,v,i)=>a+v*y[i],0);
const col=(M,j)=>M.map(r=>r[j]);
const mv=(M,v)=>M.map(r=>dot(r,v));
const clamp=x=>Math.min(1,Math.max(0,x));
const angle=(a,b)=>Math.acos(clamp(Math.abs(dot(a,b))))*180/Math.PI;
const det=A=>dot(A[0],[A[1][1]*A[2][2]-A[1][2]*A[2][1],A[1][2]*A[2][0]-A[1][0]*A[2][2],A[1][0]*A[2][1]-A[1][1]*A[2][0]]);
let checks=0;
function ck(test){if(!test)throw Error("validation "+checks);checks++}
function eig(A){
 let H=A.map(x=>x.slice()),V=I();
 // Orthogonal Jacobi rotations: H <- J^T H J, V <- V J.
 for(let step=0;step<80;step++){
  let [p,q]=[[0,1],[0,2],[1,2]].reduce((a,b)=>Math.abs(H[a[0]][a[1]])>=Math.abs(H[b[0]][b[1]])?a:b);
  if(Math.abs(H[p][q])<1e-14)break;
  let theta=.5*Math.atan2(2*H[p][q],H[q][q]-H[p][p]),c=Math.cos(theta),s=Math.sin(theta);
  for(let i=0;i<3;i++){let x=H[i][p],y=H[i][q];H[i][p]=c*x-s*y;H[i][q]=s*x+c*y}
  for(let j=0;j<3;j++){let x=H[p][j],y=H[q][j];H[p][j]=c*x-s*y;H[q][j]=s*x+c*y}
  for(let i=0;i<3;i++){let x=V[i][p],y=V[i][q];V[i][p]=c*x-s*y;V[i][q]=s*x+c*y}
 }
 let order=[0,1,2].sort((a,b)=>H[b][b]-H[a][a]),l=order.map(i=>H[i][i]),v=order.map(i=>col(V,i));
 for(let i=0;i<3;i++){
  let av=mv(A,v[i]);for(let k=0;k<3;k++)ck(Math.abs(av[k]-l[i]*v[i][k])<1e-10);
  for(let j=0;j<3;j++)ck(Math.abs(dot(v[i],v[j])-(i===j?1:0))<1e-12);
 }
 ck(Math.abs(l.reduce((a,x)=>a+x,0)-(A[0][0]+A[1][1]+A[2][2]))<1e-10);
 ck(Math.abs(l.reduce((a,x)=>a*x,1)-det(A))<1e-9);
 return {l,v};
}
function cov(n,lam){
 let sums=[0,0,0],cross=I().map(x=>x.map(()=>0));
 for(let i=0;i<n;i++){
  let x=lam.map(z=>Math.sqrt(z)*norm());for(let j=0;j<3;j++){sums[j]+=x[j];for(let k=0;k<3;k++)cross[j][k]+=x[j]*x[k]}
 }
 return cross.map((row,j)=>row.map((x,k)=>(x-sums[j]*sums[k]/n)/(n-1)));
}
function proj(v){return I().map((row,i)=>row.map((_,j)=>v[0][i]*v[0][j]+v[1][i]*v[1][j]))}
function frob(A,B){return Math.sqrt(A.reduce((a,r,i)=>a+r.reduce((b,x,j)=>b+(x-B[i][j])**2,0),0))}
let out=[];
for(let n of [50,200,1000])for(let gap of [0,.02,.2,.8])for(let third of [.25,1.95]){
 let v1=[],v2=[],loss=[],bad=0,lambda=[2+gap,2,third];
 for(let rep=0;rep<120;rep++){
  let a=eig(cov(n,lambda)),b=eig(cov(n,lambda));
  let component=angle(a.v[0],b.v[0]),subspace=angle(a.v[2],b.v[2]);
  let d=frob(proj(a.v),proj(b.v));
  ck(Math.abs(d-Math.SQRT2*Math.sin(subspace*Math.PI/180))<1e-9);
  let population1=dot(a.v[0],mv([[lambda[0],0,0],[0,lambda[1],0],[0,0,lambda[2]]],a.v[0]));
  let population2=dot(a.v[1],mv([[lambda[0],0,0],[0,lambda[1],0],[0,0,lambda[2]]],a.v[1]));
  let excess=lambda[0]+lambda[1]-population1-population2;
  ck(excess>=-1e-10);ck(excess<=lambda[0]-lambda[2]+1e-10);
  v1.push(component);v2.push(subspace);loss.push(excess);bad+=component>30&&subspace<10;
 }
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 out.push({n,gap,third,pairs:v1.length,componentMean:mean(v1),subspaceMean:mean(v2),meanExcessLoss:mean(loss),largeRotationStableSubspace:bad});
}
let analytic=0;
// Independent exact eigenvalue, leading-direction and rank-2 projector controls.
for(let gap of [1e-6,.001,.02,.2,.8])for(let k=0;k<72;k++){
 let th=k*Math.PI/72,c=Math.cos(th),s=Math.sin(th),l=2+gap,m=2,A=[[l*c*c+m*s*s,(l-m)*c*s,0],[(l-m)*c*s,l*s*s+m*c*c,0],[0,0,.25]],r=eig(A);
 ck(Math.abs(r.l[0]-l)<1e-10);ck(Math.abs(r.l[1]-m)<1e-10);ck(Math.abs(r.l[2]-.25)<1e-10);ck(1-Math.abs(dot(r.v[0],[c,s,0]))<1e-10);ck(frob(proj(r.v),[[1,0,0],[0,1,0],[0,0,0]])<1e-10);analytic++;
}
return {checks,analytic,out}
}
const first=study(),second=study();
if(JSON.stringify(first)!==JSON.stringify(second)) throw Error("repeat mismatch");
console.log(JSON.stringify(first,null,2));
```
