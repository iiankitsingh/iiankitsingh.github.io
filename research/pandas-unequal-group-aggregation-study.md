# Unequal-group aggregation: pooled versus macro averages

Independent reproducible data-science study, 30 December 2026. Python 3.12.16, NumPy 2.3.5, pandas 2.2.3.

Let n_g be group size and mu_g group mean. Pooled minus macro average equals Cov_g(n_g,mu_g)/Mean_g(n_g), with population normalization and equal group weight.

360 synthetic scenarios, 24 groups each of sizes 4–128, outcomes negatively, independently or positively associated with group size. Executed 361,000 original rows, 11,160 checks (exact rational references, covariance identity, duplication and equal-size controls).

|Size association|Mean pooled|Mean macro|Mean difference|Mean absolute difference|
|---|---:|---:|---:|---:|
|Negative|73.554264|95.175396|−21.621132|21.621132|
|None|100.006621|99.943346|0.063275|1.077382|
|Positive|126.380103|104.842196|21.537908|21.537908|

Pooled was lower in all 120 negative scenarios and higher in all 120 positive scenarios. Duplicating one group's observations preserves macro but generally changes pooled; equal sizes always gave identical estimates.

## Reproduction

```python
import sys
import numpy as np
import pandas as pd
from fractions import Fraction

print(sys.version.split()[0], np.__version__, pd.__version__)
rng = np.random.default_rng(20261230)
checks = 0
out = []
for association in (-1, 0, 1):
    for scenario in range(120):
        n = 24
        size = rng.choice([4, 8, 16, 32, 64, 128], n)
        group_mu = 100 + association * (size // 2 - 16) + rng.integers(-10, 11, n)
        values = [rng.integers(-8, 9, k) + mu for k, mu in zip(size, group_mu)]
        df = pd.DataFrame({"group": np.repeat(np.arange(n), size),
                           "y": np.concatenate(values)})
        agg = df.groupby("group").y.agg(["mean", "size", "sum"])
        means = [Fraction(int(v.sum()), len(v)) for v in values]
        pool = Fraction(sum(int(v.sum()) for v in values), int(size.sum()))
        macro = sum(means) / n
        row_mean = df.y.mean()
        group_mean = agg["mean"].mean()
        weighted = np.average(agg["mean"], weights=agg["size"])
        pop_cov = np.mean((size - size.mean()) * (agg["mean"].to_numpy() - group_mean))
        assert np.allclose(agg["mean"], list(map(float, means)), rtol=0, atol=1e-12)
        checks += n
        for actual, expected in [(row_mean, float(pool)), (group_mean, float(macro)),
                                 (row_mean, weighted),
                                 (row_mean - group_mean, pop_cov / size.mean())]:
            assert np.isclose(actual, expected, rtol=0, atol=1e-12)
            checks += 1
        j = int(rng.integers(n))
        duplicate = pd.concat([df, df[df.group == j]], ignore_index=True)
        assert np.isclose(duplicate.groupby("group").y.mean().mean(),
                          group_mean, rtol=0, atol=1e-12)
        checks += 1
        expected = Fraction(sum(int(v.sum()) for v in values) + int(values[j].sum()),
                            int(size.sum() + size[j]))
        assert np.isclose(duplicate.y.mean(), float(expected), rtol=0, atol=1e-12)
        checks += 1
        equal = pd.DataFrame({"group": np.repeat(np.arange(n), 4),
                              "y": np.concatenate([v[:4] for v in values])})
        assert np.isclose(equal.y.mean(), equal.groupby("group").y.mean().mean(),
                          rtol=0, atol=1e-12)
        checks += 1
        out.append([association, len(df), row_mean, group_mean,
                    row_mean - group_mean, size.max() / size.min()])
print("scenarios", len(out), "rows", sum(x[1] for x in out), "checks", checks)
result = pd.DataFrame(out, columns=["association", "rows", "pooled", "macro", "gap", "size_ratio"])
for a, frame in result.groupby("association"):
    print(a, "pooled", frame.pooled.mean(), "macro", frame.macro.mean(),
          "mean gap", frame.gap.mean(), "mean absolute gap", frame.gap.abs().mean(),
          "positive", (frame.gap > 0).sum(), "negative", (frame.gap < 0).sum())
```

Expected summary: scenarios 360 rows 361000 checks 11160.

## Limitations

Pooled targets average observation, macro targets average group; choose based on scientific or operational question. Synthetic outcomes only, no survey weighting, missing data or confidence intervals. Group-level dependence warrants separate uncertainty treatment. No upstream defect, submission, endorsement or merge claimed.
