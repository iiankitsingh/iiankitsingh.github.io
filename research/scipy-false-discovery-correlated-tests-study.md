# Multiple-testing correction under correlated Gaussian tests: a SciPy reproducibility study

Independent research | December 30, 2026. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.

Compared unadjusted testing, Benjamini–Hochberg (BH), and Benjamini–Yekutieli (BY) across 120,000 simulated experiments with 100 tests each. Equicorrelation rho = 0, 0.3, 0.7; zero or ten signals shifted by 2.5 standard deviations; nominal level 0.05; 20,000 simulations per configuration. False discovery rate (FDR) is mean V/max(R,1), power is the fraction of actual signals rejected.

| Correlation | Signals | Unadjusted FDR | BH FDR | BY FDR | Unadjusted power | BH power | BY power |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0 | 99.455% | 5.315% | 1.025% | — | — | — |
| 0.0 | 10 | 34.595% | 4.576% | 0.924% | 80.417% | 36.254% | 16.046% |
| 0.3 | 0 | 74.775% | 4.120% | 0.810% | — | — | — |
| 0.3 | 10 | 24.373% | 3.949% | 0.765% | 80.264% | 36.255% | 17.367% |
| 0.7 | 0 | 37.350% | 1.980% | 0.510% | — | — | — |
| 0.7 | 10 | 13.886% | 3.036% | 0.662% | 80.251% | 36.719% | 19.050% |

Under independent global nulls, theoretical unadjusted FDR is 1−0.95^100 = 0.994079. The BH estimate 0.053150 is approximately two Monte Carlo standard errors above 0.05 and does not imply a defect. All 24,000,000 step-up decisions, 48,000 adjusted p-values and 48,000 tied decisions agreed with independently implemented formulas; two executions produced identical output.

## Reproduce

```python
import sys
import numpy as np
import scipy
from scipy.special import ndtr
from scipy.stats import false_discovery_control

M, N, Q, BATCH = 100, 20000, .05, 1000
RANKS = np.arange(1, M + 1)
HM = np.sum(1 / RANKS)

def oracle(p, method):
    """Direct step-up cutoff in original order."""
    factor = 1 if method == "bh" else HM
    ordered = np.sort(p, axis=-1)
    k = np.max(np.where(ordered <= Q * RANKS / (M * factor), RANKS, 0), axis=-1)
    cutoff = np.take_along_axis(ordered, np.maximum(k - 1, 0)[:, None], axis=-1)
    return (k[:, None] > 0) & (p <= cutoff)

def simulate():
    rng = np.random.default_rng(20261230)
    total_checks = 0
    print("Python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    print("rho signals method FDR MCSE power mean_R P(R>0)")
    for rho in (0, .3, .7):
        for signals in (0, 10):
            sums = {method: np.zeros(5) for method in ("none", "bh", "by")}
            for b in range(N // BATCH):
                common = rng.standard_normal((BATCH, 1))
                z = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal((BATCH, M))
                z[:, :signals] += 2.5
                p = ndtr(-z)
                for method in ("none", "bh", "by"):
                    if method == "none":
                        rejected = p <= Q
                    else:
                        adjusted = false_discovery_control(p, axis=1, method=method)
                        rejected = adjusted <= Q
                        np.testing.assert_array_equal(rejected, oracle(p, method))
                        total_checks += p.size
                    ntrue = rejected[:, :signals].sum(axis=1)
                    nfalse = rejected[:, signals:].sum(axis=1)
                    r = ntrue + nfalse
                    fdp = nfalse / np.maximum(r, 1)
                    sums[method] += [fdp.sum(), (fdp ** 2).sum(), ntrue.sum(), r.sum(), (r > 0).sum()]
            for method, s in sums.items():
                fdr = s[0] / N
                mcse = np.sqrt((s[1] - N * fdr ** 2) / (N * (N - 1)))
                power = s[2] / (N * signals) if signals else float("nan")
                print(f"{rho:.1f} {signals:2d} {method:4s} {fdr:.6f} {mcse:.6f} {power:.6f} {s[3]/N:.6f} {s[4]/N:.6f}")
    rng = np.random.default_rng(101)
    p = rng.choice([0., .0001, .001, .01, .03, .05, .25, .5, 1.], size=(240, 100))
    order = np.argsort(p, axis=1)
    ps = np.take_along_axis(p, order, axis=1)
    adjusted_checks = 0
    for method in ("bh", "by"):
        factor = 1 if method == "bh" else HM
        raw = ps * M * factor / RANKS
        exact = np.empty_like(raw)
        for i in range(M):
            exact[:, i] = np.minimum(1, np.min(raw[:, i:], axis=1))
        expected = np.empty_like(exact)
        np.put_along_axis(expected, order, exact, axis=1)
        actual = false_discovery_control(p, axis=1, method=method)
        np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=1e-13)
        np.testing.assert_array_equal(actual <= Q, oracle(p, method))
        adjusted_checks += p.size
    print("decision comparisons", total_checks, "adjusted-p comparisons", adjusted_checks, "tied decision comparisons", adjusted_checks)
    print("Independent global-null unadjusted theoretical FDR", f"{1-(1-Q)**M:.6f}")

if __name__ == "__main__":
    simulate()
```

Verified output:

```text
Python 3.12.16 numpy 2.3.5 scipy 1.17.0
rho signals method FDR MCSE power mean_R P(R>0)
0.0  0 none 0.994550 0.000521 nan 5.009350 0.994550
0.0  0 bh   0.053150 0.001586 nan 0.059250 0.053150
0.0  0 by   0.010250 0.000712 nan 0.010350 0.010250
0.0 10 none 0.345947 0.000815 0.804170 12.557900 1.000000
0.0 10 bh   0.045763 0.000744 0.362540 3.863600 0.935700
0.0 10 by   0.009235 0.000481 0.160455 1.630350 0.716250
0.3  0 none 0.747750 0.003071 nan 4.918750 0.747750
0.3  0 bh   0.041200 0.001405 nan 0.157000 0.041200
0.3  0 by   0.008100 0.000634 nan 0.014750 0.008100
0.3 10 none 0.243727 0.001503 0.802640 12.518300 0.998900
0.3 10 bh   0.039488 0.000755 0.362545 4.178000 0.769300
0.3 10 by   0.007653 0.000309 0.173670 1.805000 0.538550
0.7  0 none 0.373500 0.003421 nan 4.848800 0.373500
0.7  0 bh   0.019800 0.000985 nan 0.974550 0.019800
0.7  0 by   0.005100 0.000504 nan 0.144550 0.005100
0.7 10 none 0.138857 0.001696 0.802510 12.486200 0.969800
0.7 10 bh   0.030359 0.000928 0.367185 4.949150 0.552200
0.7 10 by   0.006623 0.000403 0.190495 2.100100 0.352850
decision comparisons 24000000 adjusted-p comparisons 48000 tied decision comparisons 48000
Independent global-null unadjusted theoretical FDR 0.994079
```

## Limitations

BH controls FDR under independence and specified positive-dependence conditions; BY offers control under more general dependence assumptions but is conservative. Here, a Gaussian one-sided test, one strength and family size and three equicorrelations were examined, not all dependence or invalid p-values. Numerical comparisons used floating-point tolerance, not exact symbolic arithmetic. No defect or upstream contribution claimed.

References: [SciPy false_discovery_control](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html); Benjamini and Hochberg (1995), JRSS B 57(1), 289–300; Benjamini and Yekutieli (2001), Annals of Statistics 29(4), 1165–1188.
