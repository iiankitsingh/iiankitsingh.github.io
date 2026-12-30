# Point-in-time alignment with pandas.merge_asof: direction, tolerance and forecast validity

Independent reproducibility study | 30 December 2026

Python 3.12.16, pandas 2.2.3, NumPy 2.3.5.

An as-of join can match timestamps correctly while introducing future information into an offline model evaluation. Across 576 grouped integer and UTC datetime configurations, all 141,696 row-identifier and timestamp comparisons matched an exhaustive reference.

| Direction | Tolerance (exact allowed) | Matched | Future | Future share |
|---|---:|---:|---:|---:|
| Backward | 2 | 1290 | 0 | 0% |
| Forward | 2 | 1294 | 552 | 42.66% |
| Nearest | 2 | 1440 | 238 | 16.53% |
| Backward | None | 1476 | 0 | 0% |
| Forward | None | 1475 | 733 | 49.69% |
| Nearest | None | 1476 | 245 | 16.60% |

Without exact matches, nearest at tolerance 2 used the future in 477/1402 matches (34.02%). Strictly forward used future information whenever matched.

A synthetic forecasting example (20 seeds, three groups, 500 periods, first 350 train) yielded the following results, over 9,000 held-out decision rows per direction and 90,000 total alignments:

| Direction | Pooled RMSE | Intercept-only | Unavailable held-out features |
|---|---:|---:|---:|
| Backward | 1.013426 | 1.128867 | 0% |
| Forward | 0.542878 | 1.128867 | 100% |
| Nearest | 0.542878 | 1.128867 | 100% |

Apparent 46.4% RMSE improvement was attributable to post-decision features in this constructed example. All 180,000 availability/completeness checks passed; two executions yielded identical results.

## Reproduce

```python
import platform
import numpy as np
import pandas as pd

DIRECTIONS = ("backward", "forward", "nearest")
TOLS = (None, 0, 2, 7)

def fixture(seed):
    rng = np.random.default_rng(seed)
    l = pd.DataFrame(
        [(g, t) for g in range(3) for t in range(41)],
        columns=["g", "t"],
    )
    r = pd.DataFrame(
        [(g, int(t), g * 1000 + i)
         for g in range(3)
         for i, t in enumerate(rng.integers(-6, 47, 35))],
        columns=["g", "rt", "rid"],
    )
    return (l.sort_values("t", kind="stable"),
            r.sort_values("rt", kind="stable"))

def oracle(l, r, direction, exact, tol):
    by_group = {g: list(zip(s.rt, s.rid)) for g, s in r.groupby("g")}
    answer = []
    for g, t in l.itertuples(index=False, name=None):
        candidates = [(s, i) for s, i in by_group[g] if exact or s != t]
        b = [p for p in candidates if p[0] <= t]
        f = [p for p in candidates if p[0] >= t]
        b = b[-1] if b else None
        f = f[0] if f else None
        if direction == "backward":
            p = b
        elif direction == "forward":
            p = f
        else:
            # Observed nearest tie convention in tested version.
            p = (b if f is None or
                 (b is not None and t - b[0] <= f[0] - t) else f)
        if p is None or (tol is not None and abs(t - p[0]) > tol):
            answer.append((-1, -999))
        else:
            answer.append((p[1], p[0]))
    return np.asarray(answer)

def aligned(l, r, d, exact=True, tol=None):
    return pd.merge_asof(
        l, r, left_on="t", right_on="rt", by="g", direction=d,
        allow_exact_matches=exact, tolerance=tol,
    )

def test_alignment():
    counts = {}
    nchecks = 0
    for seed in range(12):
        l, r = fixture(seed)
        ld = l.assign(t=pd.to_datetime(l.t, unit="s", utc=True))
        rd = r.assign(rt=pd.to_datetime(r.rt, unit="s", utc=True))
        for d in DIRECTIONS:
            for exact in (True, False):
                for tol in TOLS:
                    m = aligned(l, r, d, exact, tol)
                    actual = np.column_stack([
                        m.rid.fillna(-1), m.rt.fillna(-999)
                    ]).astype(int)
                    ref = oracle(l, r, d, exact, tol)
                    np.testing.assert_array_equal(actual, ref)
                    md = aligned(ld, rd, d, exact,
                                 None if tol is None else pd.Timedelta(seconds=tol))
                    dt_actual = np.column_stack([
                        md.rid.fillna(-1),
                        (md.rt - pd.Timestamp("1970-01-01", tz="UTC")
                        ).dt.total_seconds().fillna(-999)
                    ]).astype(int)
                    np.testing.assert_array_equal(dt_actual, ref)
                    nchecks += actual.size + dt_actual.size
                    matched = m.rt.notna()
                    future = matched & (m.rt > m.t)
                    prev = counts.setdefault((d, exact, tol), np.zeros(3, dtype=int))
                    prev += [len(m), matched.sum(), future.sum()]
    print("oracle configs=576 rows=70848 field_checks=", nchecks, sep="")
    print("direction exact tolerance total matched future future/matched%")
    for k, v in counts.items():
        if k[0] == "backward":
            assert v[2] == 0
        print(*k, *v, f"{100*v[2]/v[1]:.2f}" if v[1] else "NA")

def test_forecast():
    results = {d: [] for d in DIRECTIONS}
    all_checks = 0
    for seed in range(20):
        rng = np.random.default_rng(seed + 100)
        g = np.repeat(np.arange(3), 500)
        period = np.tile(np.arange(500), 3)
        t = 10 * period
        past, future, noise = rng.normal(size=(3, len(t)))
        y = 0.5 * past + future + 0.2 * noise
        l = pd.DataFrame(dict(g=g, t=t, y=y, period=period)).sort_values("t", kind="stable")
        r = pd.DataFrame(dict(g=np.tile(g, 2), rt=np.r_[t - 2, t + 1],
                              x=np.r_[past, future])).sort_values("rt", kind="stable")
        for d in DIRECTIONS:
            m = aligned(l, r, d, tol=2)
            np.testing.assert_array_equal(m.rt - m.t, -2 if d == "backward" else 1)
            assert m.x.notna().all()
            all_checks += 2 * len(m)
            train = m.period < 350
            test = ~train
            x = np.column_stack([np.ones(len(m)), m.x])
            fit = np.linalg.lstsq(x[train], m.y[train], rcond=None)[0]
            err = m.y[test] - x[test] @ fit
            base = m.y[test] - m.y[train].mean()
            results[d].append([np.mean(err**2), np.mean(base**2),
                               (m.loc[test, "rt"] > m.loc[test, "t"]).mean()])
    print("forecast matches: 90000, availability/completeness checks:", all_checks)
    print("direction pooled_RMSE intercept_RMSE future_test_fraction")
    for d, v in results.items():
        mse, base, frac = np.mean(v, axis=0)
        print(d, f"{np.sqrt(mse):.6f}", f"{np.sqrt(base):.6f}", f"{frac:.6f}")
    print("held-out decision rows per direction=9000, train=21000")

print("Python", platform.python_version(), "pandas", pd.__version__, "NumPy", np.__version__)
test_alignment()
test_forecast()
```

## Interpretation and limitations

Join against actual feature availability, not merely event date. Backward matching is appropriate for causal prediction only if the keys genuinely denote availability. Forward and nearest remain useful for retrospective and synchronization tasks. This experiment covers one installed pandas version, fixed seeds, UTC datetime and integer keys, and the observed nearest tie convention; the simulated error reduction does not generalize to production.

Reference: [pandas merge_asof documentation, version 2.2](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.merge_asof.html). This illustrates documented semantics, not a pandas defect, upstream submission or merged contribution.
