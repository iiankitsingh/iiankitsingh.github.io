# Sampled numerical integration: grid regularity, convergence and aliasing

Independent numerical study | December 30, 2026

## Abstract

This experiment compares SciPy’s composite trapezoidal and Simpson integration methods using smooth functions with exact analytical integrals. It demonstrates why grid resolution and the frequency content of an integrand matter even when quadrature behaves correctly.

At 64 intervals on a regular grid, Simpson's median absolute error across six smooth test functions was approximately 3,387 times smaller than that of the trapezoidal rule. However, this advantage did not extend to undersampled oscillatory functions.

## Experimental design

Using Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0, two identical runs evaluated 400 grid configurations, 4,800 smooth-function integral evaluations, 4,000 periodic-function integral evaluations, 12,000 independent formula comparisons, 2,200 polynomial exactness assertions, and 200 full-aliasing controls. Every assertion passed. Regular grids are repeated controls, rather than independent random observations. Each jittered grid uses deterministic seeded random perturbations of up to 30% of the regular step size.

## Results

Median absolute error over six smooth nonperiodic test functions:

| Intervals | Grid | Trapezoidal | Simpson |
|---:|---|---:|---:|
| 16 | Regular | 9.3044e-4 | 8.2516e-6 |
| 16 | Jittered | 1.1345e-3 | 5.4790e-5 |
| 32 | Regular | 2.3266e-4 | 2.7328e-7 |
| 32 | Jittered | 3.2308e-4 | 5.6901e-6 |
| 64 | Regular | 5.8168e-5 | 1.7175e-8 |
| 64 | Jittered | 7.9741e-5 | 4.7873e-7 |
| 128 | Regular | 1.4542e-5 | 1.0753e-9 |
| 128 | Jittered | 1.6807e-5 | 5.2042e-8 |
| 256 | Regular | 3.6356e-6 | 6.7232e-11 |
| 256 | Jittered | 4.2453e-6 | 4.6905e-9 |

### Oscillatory integrals

For the periodic function f(x)=1+cos(2πkx) on [0,1], the exact integral is 1 for every positive integer frequency k.

At 64 intervals:

| Grid | Frequency | Trapezoidal median absolute error | Simpson median absolute error |
|---|---:|---:|---:|
| Regular | 1 | 0 | 1.11e-16 |
| Regular | 16 | 2.22e-16 | 2.22e-16 |
| Regular | 32 | 0 | 0.333333 |
| Regular | 64 | 1 | 1 |
| Regular | 65 | 6.00e-15 | 5.88e-15 |
| Jittered | 1 | 1.21e-5 | 2.42e-6 |
| Jittered | 16 | 0.007838 | 0.010688 |
| Jittered | 32 | 0.011107 | 0.339102 |
| Jittered | 64 | 0.517553 | 0.516420 |
| Jittered | 65 | 0.057514 | 0.062304 |

At frequency 64, the regular grid samples coincide with every oscillation's peak. Both rules correctly integrate the resulting constant-looking sampled values as 2, despite the underlying function's true integral of 1. At frequency 32, the composite Simpson weights interact differently with the alternating samples than the trapezoidal weights do.

These outcomes arise from quadrature and sampling mathematics rather than a software defect. A small integral error at frequency 65 is not evidence that the waveform itself is adequately sampled.

## Reproduction

~~~python
import sys
import numpy as np
from scipy import __version__ as scipy_version
from scipy.integrate import trapezoid, simpson
from collections import defaultdict
from math import exp, erf, sqrt, pi, atan, sin

print("Python",sys.version.split()[0],"NumPy",np.__version__,"SciPy",scipy_version)
rng=np.random.default_rng(20261230)
errors=defaultdict(list)
harmonic=defaultdict(list)
counts=defaultdict(int)

def check(y,x):
    t=trapezoid(y,x=x)
    s=simpson(y,x=x)
    h=np.diff(x)
    t_oracle=np.sum(h*(y[:-1]+y[1:])/2)
    # Integrate each local degree-two Lagrange interpolant analytically.
    a=h[::2]
    b=h[1::2]
    w0=(a+b)*(2*a-b)/(6*a)
    w1=(a+b)**3/(6*a*b)
    w2=(a+b)*(2*b-a)/(6*b)
    s_oracle=np.sum(w0*y[:-2:2]+w1*y[1:-1:2]+w2*y[2::2])
    np.testing.assert_allclose(
        [t,s],[t_oracle,s_oracle],atol=2e-13,rtol=2e-13
    )
    counts["formula_checks"]+=2
    return t,s

smooth=[
 ("exp",np.exp,exp(1)-1),
 ("decay",lambda x:np.exp(-5*x),(1-exp(-5))/5),
 ("rational",lambda x:1/(1+25*(x-.5)**2),2*atan(2.5)/5),
 ("quartic",lambda x:x**4,.2),
 ("cosine",lambda x:np.cos(5.3*x+.2),(sin(5.5)-sin(.2))/5.3),
 ("gaussian",lambda x:np.exp(-20*(x-.5)**2),sqrt(pi/20)*erf(sqrt(5)))
]
for m in (16,32,64,128,256):
    for trial in range(40):
        for grid in ("regular","jitter"):
            x=np.linspace(0,1,m+1)
            if grid=="jitter":
                x[1:-1]+=rng.uniform(-.3,.3,m-1)/m
            assert np.all(np.diff(x)>0)
            counts["grid_checks"]+=1
            for degree in (0,1,2,3):
                vals=check(x**degree,x)
                for method,v in zip(("trap","simpson"),vals):
                    if degree<=1 or (method=="simpson" and
                        (degree==2 or (degree==3 and grid=="regular"))):
                        assert abs(v-1/(degree+1))<2e-13
                        counts["polynomial_controls"]+=1
            for name,f,truth in smooth:
                for method,v in zip(("trap","simpson"),check(f(x),x)):
                    errors[m,grid,method].append(abs(v-truth))
                    counts["smooth_integrals"]+=1
            for label,k in (("low",1),("quarter",m//4),
                            ("nyquist",m//2),("full",m),("above",m+1)):
                y=1+np.cos(2*np.pi*k*x)
                for method,v in zip(("trap","simpson"),check(y,x)):
                    harmonic[m,grid,label,method].append(abs(v-1))
                    counts["periodic_integrals"]+=1
                if grid=="regular" and label=="full":
                    assert np.max(abs(y-2))<2e-12
                    counts["alias_controls"]+=1

print(dict(counts))
print("m grid trap median smooth simpson median smooth")
for m in (16,32,64,128,256):
    for grid in ("regular","jitter"):
        print(m,grid,*(f"{np.median(errors[m,grid,method]):.9g}"
                      for method in ("trap","simpson")))
print("m=64 periodic median absolute error: grid frequency trap simpson")
for grid in ("regular","jitter"):
    for label in ("low","quarter","nyquist","full","above"):
        print(grid,label,*(f"{np.median(harmonic[64,grid,label,method]):.9g}"
                           for method in ("trap","simpson")))
print("m=64 regular alias frequency details: k=32 and k=64")
for label in ("nyquist","full"):
    for method in ("trap","simpson"):
        print(label,method,
              f"{np.max(harmonic[64,'regular',label,method]):.9g}")
~~~

### Observed output

~~~text
Python 3.12.16 NumPy 2.3.5 SciPy 1.17.0
{'grid_checks': 400, 'formula_checks': 12000, 'polynomial_controls': 2200, 'smooth_integrals': 4800, 'periodic_integrals': 4000, 'alias_controls': 200}
m grid trap median smooth simpson median smooth
16 regular 0.000930437414 8.25155648e-06
16 jitter 0.00113448658 5.47899121e-05
32 regular 0.000232660451 2.73276181e-07
32 jitter 0.000323082138 5.6900583e-06
64 regular 5.81683063e-05 1.71752871e-08
64 jitter 7.97413362e-05 4.78733534e-07
128 regular 1.45422762e-05 1.07526965e-09
128 jitter 1.68066982e-05 5.2042132e-08
256 regular 3.63558152e-06 6.72324696e-11
256 jitter 4.2452779e-06 4.69046965e-09
m=64 periodic median absolute error: grid frequency trap simpson
regular low 0 1.11022302e-16
regular quarter 2.22044605e-16 2.22044605e-16
regular nyquist 0 0.333333333
regular full 1 1
regular above 5.99520433e-15 5.88418203e-15
jitter low 1.20805198e-05 2.42247555e-06
jitter quarter 0.00783794795 0.010687648
jitter nyquist 0.0111071585 0.339101772
jitter full 0.517553052 0.516420192
jitter above 0.0575138227 0.0623035343
m=64 regular alias frequency details: k=32 and k=64
nyquist trap 0
nyquist simpson 0.333333333
full trap 1
full simpson 1
~~~

## Practical implications and limitations

Higher-order integration can substantially improve accuracy for well-resolved smooth data, but cannot recover information absent from the samples. Where additional evaluations are possible, compare estimates on finer grids while considering the integrand's oscillation scale. Grid refinement alone can also be misleading if multiple grids share an aliasing pattern.

This study considers only smooth synthetic functions, ascending grids with odd sample counts, modest jitter, double precision and a single SciPy version. It does not establish performance, behavior with discontinuities, extreme irregular spacing, noisy measurements, even sample counts or adaptive quadrature.

This is independent numerical research, not an upstream submission, peer-reviewed result or report of a SciPy defect.
