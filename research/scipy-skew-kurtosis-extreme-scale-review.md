# SciPy skewness and kurtosis at floating-point extremes

**Independent source-pinned numerical study, 31 December 2026.** This note is not a submitted PR, maintainer review, merge or upstream endorsement.

## Research question

[Issue #27489](https://github.com/scipy/scipy/issues/27489) reports that scale-invariant standardized central moments can become NaN at extreme scales. [Existing PR #27495](https://github.com/scipy/scipy/pull/27495), authored by Linchen-Xu, rescales centered values before computing moments. Does it also preserve the original data's actually representable distribution when the *mean itself* overflows or is rounded at subnormal precision?

Pinned base `f0f982afa1acf5b77334ca63a2808adae334c2d6`; PR head `d29898f93bbead8fd76b23135778359ed45de24c` (open when checked). No duplicate PR was opened.

## Experimental method

Python 3.12.16, actual SciPy 1.17.0 and NumPy 2.3.5. Compare released public functions, extracted pinned base bodies, extracted PR bodies, and an experimental binary prescaling transformation before the same PR bodies. Extraction removes decorators (finite one-dimensional ndarray input only), includes pinned `_demean` and `_moment` and the proposed helper, and supplies a narrowly scoped compatibility implementation of the newer nonmasked-count helper as the dimension length. The rest of the dependencies are those of the released installation. This is not a full SciPy source build or integration test.

52 deterministic input patterns (four fixed and 48 seeded mixed-sign/positive/negative sequences, lengths 6–129), two dtypes, twenty exponents per dtype. Generate with binary scaling, including representable subnormals and near-maximum finite inputs. 46 configurations were excluded because the scaled input was nonfinite or constant; **2,034 retained finite nonconstant arrays**. Six outputs per array: skewness with and without bias correction, Fisher excess kurtosis and Pearson kurtosis each with and without correction. Compare to a 100-digit Decimal reference calculated from the *actual binary floating-point values*, not the unrounded nominal population. Tolerances: relative and absolute 4e-5 for float32, 1e-11 for float64.

The experimental wrapper uses `frexp` on the largest absolute value, then `ldexp` on all values with its inverse binary exponent. It does not form a reciprocal that could itself overflow. The proposed moment computation then operates at ordinary magnitudes. This is an independently evaluated transformation, not a proposed upstream API change.

## Results

| Method | Agreement / 12,204 | Disagreement |
|---|---:|---:|
| Released public functions | 3,056 | 9,148 |
| Extracted pinned base | 3,056 | 9,148 |
| Existing PR computation | 9,488 | 2,716 |
| Prescale before existing PR computation | 12,204 | 0 |

Breakdown for existing proposed path (region classification by input scaling exponent, not every individual value):

| Dtype and exponent region | Compared | Matching | Nonfinite outputs |
|---|---:|---:|---:|
| float32 subnormal | 1,248 | 456 | 0 |
| float32 ordinary | 4,056 | 4,056 | 0 |
| float32 high | 798 | 144 | 654 |
| float64 subnormal | 1,248 | 284 | 0 |
| float64 ordinary | 4,368 | 4,368 | 0 |
| float64 high | 486 | 180 | 306 |

**48,816 pointwise metric comparisons and 936 ordinary-scale control comparisons per complete run; two identical outputs.** All retained inputs are finite. In the high exponent group, reductions of finite positive numbers can overflow before centering. At the subnormal end, centralizing before normalization can round away much of the representable structure. For example, a float64 sample containing zero and the smallest positive subnormal multiples (pattern proportional to [0, 0, 1, 1, 2, 3]) has biased skewness 0.48757 in the exact-input reference; the extracted proposed path gives 0.92582. Normalizing the entire sample first agrees with the reference. This is not evidence of a regression at normal scales: the proposed path matches every ordinary-region output in this study.

## Scope and limitations

This deliberately stresses extreme numeric scales, not frequency or impact in real workloads. No masked arrays, missing values, Array API backends, axis reductions, nearly constant inputs specifically engineered around the precision-loss threshold, small samples, or full test suite. Input rounding itself cannot be undone; the reference is computed from observed stored values only. The prescaling result supports further investigation, not a blanket guarantee or a claim of upstream acceptance.

## Replay

In a fresh scratch Git directory:

```sh
git init
git fetch --depth=1 --filter=blob:none https://github.com/scipy/scipy.git refs/pull/27495/head:refs/remotes/review/pr f0f982afa1acf5b77334ca63a2808adae334c2d6
python -m venv .venv
.venv/bin/pip install scipy==1.17.0 numpy==2.3.5
# Save the following Python block as study.py.
.venv/bin/python study.py > run1.txt
.venv/bin/python study.py > run2.txt
diff -u run1.txt run2.txt
```

```python
import ast, collections, decimal, inspect, math, subprocess, warnings
import numpy as np
import scipy
from scipy import stats
from scipy.stats import _stats_py as sp
D=decimal.Decimal
BASE="f0f982afa1acf5b77334ca63a2808adae334c2d6"
HEAD="d29898f93bbead8fd76b23135778359ed45de24c"
def source(rev):
    return ast.parse(subprocess.check_output(["git","show",f"{rev}:scipy/stats/_stats_py.py"],text=True))
def body(tree,name):
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    node.decorator_list=[]
    return node
def load_functions(rev):
    tree=source(rev)
    ns=vars(sp).copy()
    ns["_count_nonmasked"] = lambda a, axis, xp: a.shape[axis] # finite 1D ndarray only
    names=["_demean","_moment","skew","kurtosis"]
    if rev==HEAD:names.insert(2,"_scaled_moments")
    for name in names:
        node=body(tree,name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<pinned revision>","exec"),ns)
    return ns["skew"],ns["kurtosis"]
base=load_functions(BASE)
candidate=load_functions(HEAD)
def reference(a):
    with decimal.localcontext() as ctx:
        ctx.prec=100
        xx=[D.from_float(float(v)) for v in a]
        n=D(len(xx))
        mu=sum(xx)/n
        c=[v-mu for v in xx]
        m2=sum(v*v for v in c)/n
        if m2==0:return None
        g1=(sum(v**3 for v in c)/n)/(m2*m2.sqrt())
        b2=(sum(v**4 for v in c)/n)/(m2*m2)
        g2=b2-3
        G1=(n*(n-1)).sqrt()/(n-2)*g1
        G2=(n-1)/((n-2)*(n-3))*((n+1)*g2+6)
        return np.array([float(q) for q in [g1,G1,g2,G2,b2,G2+3]])
def evaluate(pair,a):
    skew,kurt=pair
    with warnings.catch_warnings(),np.errstate(all="ignore"):
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.array([skew(a,bias=True),skew(a,bias=False),
                         kurt(a,bias=True),kurt(a,bias=False),
                         kurt(a,fisher=False,bias=True),kurt(a,fisher=False,bias=False)],dtype=float)
def prescale(a):
    # A binary exponent is safer than constructing a huge reciprocal.
    _,exp=np.frexp(np.max(np.abs(a)))
    return np.ldexp(a,-int(exp))
def main():
    rng=np.random.default_rng(27489)
    patterns=[
      np.array([.125,.25,.375,.625,1.125,1.5]),
      np.array([-1.5,-1.,-.5,.125,.5,1.5]),
      np.array([1.,1.125,1.25,1.5,1.75,1.875]),
      np.array([-1.875,-1.75,-1.5,-1.25,-1.125,-1.]),
    ]
    for n in (6,17,64,129):
        for j in range(12):
            x=rng.integers(-15,16,size=n)/8
            if j%3==0:x=np.abs(x)+.125
            if j%3==1:x=-np.abs(x)-.125
            patterns.append(x)
    cfgs=[
      (np.float32,[-148,-145,-140,-130,-126,-100,-80,-50,-30,-10,0,10,30,50,80,100,120,125,126,127]),
      (np.float64,[-1073,-1070,-1060,-1040,-1022,-1000,-750,-600,-500,-250,-100,0,100,250,500,600,750,1000,1020,1023])
    ]
    methods=["release","base","candidate","prescale_then_candidate"]
    counts=collections.Counter()
    examples={}
    checked=0
    omitted=0
    for dtype,exponents in cfgs:
      name=dtype.__name__
      tol=4e-5 if dtype==np.float32 else 1e-11
      for e in exponents:
        for j,p in enumerate(patterns):
          with np.errstate(all="ignore"):
            a=np.ldexp(p.astype(dtype),e)
          if not np.isfinite(a).all() or np.ptp(a.astype(np.longdouble))==0:
            omitted+=1
            continue
          expected=reference(a)
          assert expected is not None and np.isfinite(expected).all()
          checked+=1
          region="subnormal" if e<np.finfo(dtype).minexp else ("high" if e>=np.finfo(dtype).maxexp-4 else "ordinary")
          for m,got in [
            ("release",evaluate((stats.skew,stats.kurtosis),a)),
            ("base",evaluate(base,a)),
            ("candidate",evaluate(candidate,a)),
            ("prescale_then_candidate",evaluate(candidate,prescale(a)))]:
            matches=np.isclose(got,expected,rtol=tol,atol=tol)
            counts[m,name,region,"total"]+=6
            counts[m,name,region,"match"]+=int(matches.sum())
            counts[m,name,region,"nonfinite"]+=int((~np.isfinite(got)).sum())
            if not matches.all() and (m,name,region) not in examples:
                examples[m,name,region]=[e,j,a.tolist()[:8],got.tolist(),expected.tolist()]
    print("versions",scipy.__version__,np.__version__)
    print("fixtures",checked,"skipped",omitted,"patterns",len(patterns),"metric outputs per method",checked*6)
    for m in methods:
        print(m,"total",sum(v for k,v in counts.items() if k[0]==m and k[-1]=="total"),"match",sum(v for k,v in counts.items() if k[0]==m and k[-1]=="match"))
        for dt in ("float32","float64"):
            for reg in ("subnormal","ordinary","high"):
                print(m,dt,reg,*[counts[m,dt,reg,label] for label in ("total","match","nonfinite")])
    for k,v in examples.items():
        if k[0] in ("candidate","prescale_then_candidate"):print("failure example",k,v)
    for m in methods:
        assert sum(v for k,v in counts.items() if k[0]==m and k[-1]=="total")==checked*6
    assert checked+omitted==len(patterns)*sum(len(es) for _,es in cfgs)
    # Additional oracle/control: all six agree with ordinary independent reference.
    for pair in ((stats.skew,stats.kurtosis),base,candidate):
        for p in patterns:
            assert np.allclose(evaluate(pair,p),reference(p),rtol=1e-11,atol=1e-11)
    print("ordinary controls",3*len(patterns)*6)
if __name__=="__main__":main()
```

Sources: linked public issue and PR; official [skew](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skew.html) and [kurtosis](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html) API documentation. Extracted upstream source remains under its existing license and is not reproduced here.
