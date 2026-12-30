# Xarray rolling variance: independent comparison of two Bottleneck fixes

Independent source-pinned validation, 31 December 2026, for the existing [Xarray issue #12228](https://github.com/pydata/xarray/issues/12228). The fixes and associated upstream PRs belong to their original authors. This note reports a separately executed comparison only; it is not an upstream submission, merged contribution, or claim of co-authorship.

## Result

| Variant | Exact commit | Accelerated cases matching oracle | Unaccelerated cases matching oracle |
|---|---|---:|---:|
| Upstream baseline | [3c457d0](https://github.com/pydata/xarray/commit/3c457d04fcb60325ae8e418cf8268ad97cde027e) | 320/640 | 572/640 |
| [PR #12230](https://github.com/pydata/xarray/pull/12230) | [14897af](https://github.com/pydata/xarray/pull/12230/commits/14897af43f10e689d0cf9c6ad0df427db5014ed1) | 460/640 | 572/640 |
| [PR #12231](https://github.com/pydata/xarray/pull/12231) | [84e3e87](https://github.com/pydata/xarray/pull/12231/commits/84e3e877da5a86759ba4f172f576a8f530d68502) | 640/640 | 572/640 |

Each revision exercised 640 configurations with acceleration on and off: 3,840 backend evaluations in total per run, repeated in independent processes. Per-case pass/fail results and output dtypes matched on repeat. The test grid used NumPy 2.6.0, pandas 3.1.2, Bottleneck 1.6.1, Dask 2026.11.0 and Xarray 2026.12.0 source checkouts. No full upstream test suite was executed in this comparison.

## Why it matters

Passing ddof to the optimized implementation fixes ordinary full-window calculations, but does not by itself ensure correct handling of partial windows with too few observations. The additional min-count and all-missing handling in #12231 addressed every accelerated case in this grid.

An independent window oracle returns NaN when the number of valid observations is <= ddof. All 68 unaccelerated discrepancies were Dask-backed (34 std, 34 var); the eager unaccelerated path matched throughout. A minimal example on the pinned base:
```python
import numpy as np
import dask.array as da
import xarray as xr

x = np.array([[1., 2., np.nan], [1., 2., 3.]])
print(np.nanvar(x, axis=-1, ddof=2))  # [nan, 2.]
print(da.nanvar(da.from_array(x, chunks=(1, 3)), axis=-1, ddof=2).compute())
# [inf, 2.]

a = xr.DataArray([1., 2., 3., np.nan], dims="x")
with xr.set_options(use_bottleneck=False, use_numbagg=False):
    print(a.rolling(x=3, min_periods=1).var(ddof=2).values)
    # [nan, nan, 2., nan]
    print(a.chunk(x=2).rolling(x=3, min_periods=1).var(ddof=2).values)
    # [nan, inf, 2., inf]
```

The Dask reduction discrepancy is already the subject of [Dask PR #13019](https://github.com/dask/dask/pull/13019), which requests that maintainers await its author's personal review. That Dask candidate was not evaluated here. The result helps explain why the Dask-backed unaccelerated path alone is not a sufficient oracle for this particular review.

## Reproduction

Check out each pinned revision and run the following compact version of the matrix with that checkout on the Python import path. The original run also saved diagnostics and output dtypes for every case. It uses four fixtures, window sizes 3 and 4, full or partial minimum periods, ddof 0–4, centered and trailing windows, eager and chunked arrays, and std/var. Explicit squared-deviation oracle, tolerance 1e-5 relative and 1e-6 absolute.

```python
import itertools
import warnings
import numpy as np
import xarray as xr

def oracle(a, window, min_periods, center, ddof, name):
    out = []
    for i in range(len(a)):
        end = i + 1 + ((window - 1) // 2 if center else 0)
        start = end - window
        data = np.asarray(a[max(0, start):min(len(a), end)], dtype="float64")
        data = data[~np.isnan(data)]
        n = len(data)
        if n < min_periods or n <= ddof:
            out.append(np.nan)
            continue
        v = np.sum((data - np.mean(data)) ** 2) / (n - ddof)
        out.append(np.sqrt(v) if name == "std" else v)
    return np.array(out)

fixtures = [
    np.array([1., 2., 4., np.nan, 3., 7., 1., 5.]),
    np.array([np.nan, 1., 2., np.nan, 5., 6., np.nan, 3.], dtype="float32"),
    np.array([1, 2, 4, 0, 3, 7, 1, 5], dtype="int32"),
    np.full(8, np.nan),
]
counts = {False: [0, 0], True: [0, 0]}
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for a, w, partial, ddof, center, lazy, name in itertools.product(
        fixtures, (3, 4), (False, True), (0, 1, 2, 3, 4),
        (False, True), (False, True), ("std", "var")
    ):
        mp = 1 if partial else w
        expected = oracle(a, w, mp, center, ddof, name)
        arr = xr.DataArray(a, dims="x")
        if lazy:
            arr = arr.chunk(x=2)
        for fast in (False, True):
            counts[fast][1] += 1
            try:
                with xr.set_options(use_bottleneck=fast, use_numbagg=False):
                    result = getattr(arr.rolling(x=w, min_periods=mp, center=center), name)(ddof=ddof).values
                counts[fast][0] += int(np.allclose(
                    result, expected, rtol=1e-5, atol=1e-6, equal_nan=True
                ))
            except Exception:
                pass
print(xr.__file__, xr.__version__, counts)
```

Interpretation: this is bounded evidence for the exact commits and dependencies listed, not evidence of merging or a guarantee of correctness for every user case. The [Xarray contribution policy](https://docs.xarray.dev/en/stable/contribute/ai-policy.html) requires contributors to personally review changes and write their own upstream communications. No duplicate issue or PR was opened.
