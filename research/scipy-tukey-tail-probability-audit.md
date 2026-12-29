# Two-group Tukey HSD and studentized-range tail-probability audit

December 30, 2026 (IST). Independent replication of [SciPy issue #27382](https://github.com/scipy/scipy/issues/27382), reported by [jorenham](https://github.com/jorenham). This is an independent portfolio study, not a new discovery or upstream submission.

## Mathematical reference

For two independent normal groups with a common variance and residual degrees of freedom ν, the studentized range for exactly two groups is distributed as √2 times the absolute Student t variate. Therefore the upper-tail probability at q equals 2 × t.sf(q/√2, ν), or twice the normal survival function in the infinite-df limit. For balanced two-group Tukey HSD, the two-sided pooled-variance t-test provides a second public-API consistency reference. Both references use numerical univariate survival functions rather than exact arithmetic.

## Experiment

SciPy 1.17.0, NumPy 2.3.5, Python 3.12.16, Linux x86-64. Nine q values (1, 2, 4, 8, 12, 16, 24, 32, 48) crossed with five degrees of freedom (5, 30, 120, 1000, infinity) give 45 probability comparisons. Independently, 24 synthetic equal-size two-group datasets vary sample size (4, 8, 16, 24) and additive mean separation (0.25, 1, 2, 4, 8, 16), fixing within-group scatter. A relative difference over 1% is flagged. Both runs produced identical JSON output.

| API / degrees of freedom | Evaluations | Relative error ≤1% | >1% | Zero with positive reference |
|---|---:|---:|---:|---:|
| studentized range, 5 | 9 | 9 | 0 | 0 |
| studentized range, 30 | 9 | 6 | 3 | 3 |
| studentized range, 120 | 9 | 4 | 5 | 4 |
| studentized range, 1000 | 9 | 4 | 5 | 0 |
| studentized range, infinity | 9 | 4 | 5 | 5 |
| **Studentized range total** | **45** | **27** | **18** | **12** |
| **Tukey HSD** | **24** | **16** | **8** | **6** |

Notably the error is not simply a zero p-value. For df=1000, q=12 through q=48 all produce the same nonzero estimate, 1.6153745008296028e-13, while the scalar references decrease from 7.674415448779615e-17 to 1.306223385944601e-168. A check that only rejects zeros would miss this plateau. At df=120, q=16 yields zero against 1.2177631240990513e-20. At n=24 and shift 4, Tukey HSD yields zero against the pooled t-test's 1.7053151307957443e-26. All reference values were positive and representable in double precision, and all relative errors were finite.

The results extend the existing issue with systematic degrees-of-freedom and probability comparisons, including a nonzero numerical floor. The analysis is limited to k=2, the tested installed version, and deterministic synthetic inputs. It neither tests the proposed general upper-tail integration approach nor claims correctness for k>2 or the latest source version. It should not be interpreted as an upstream fix or validation of a specific patch.

## Reproduce

Save as `audit.py`, install the stated dependencies in an isolated environment, and run `python audit.py` twice. The JSON contains individual observations and summary counters.

```python
import json, platform
import numpy as np
import scipy
from scipy import stats

# For exactly two groups: P(Q >= q) = 2*P(t_df >= q/sqrt(2)).
rows=[]
for df in [5,30,120,1000,np.inf]:
    for q in [1,2,4,8,12,16,24,32,48]:
        x=q/np.sqrt(2)
        reference=float(2*(stats.norm.sf(x) if np.isinf(df) else stats.t.sf(x,df)))
        observed=float(stats.studentized_range.sf(q,2,df))
        rows.append(dict(df=str(df),q=q,reference=reference,observed=observed))
def summarize(rows):
    rel=np.array([abs(r["observed"]/r["reference"]-1) for r in rows])
    return dict(n=len(rows), relative_error_le_1pct=int(np.sum(rel<=.01)),
                relative_error_gt_1pct=int(np.sum(rel>.01)),
                nonfinite=int(np.sum(~np.isfinite(rel))),
                zero_with_positive_reference=sum(r["observed"]==0 and r["reference"]>0 for r in rows))
# Balanced, equal-variance two-group construction; fixed scatter, controlled mean shift.
hsd_rows=[]
for n in [4,8,16,24]:
    a=np.linspace(-1,1,n)
    for offset in [0.25,1.,2.,4.,8.,16.]:
        b=a+offset
        reference=float(stats.ttest_ind(a,b,equal_var=True).pvalue)
        observed=float(stats.tukey_hsd(a,b).pvalue[0,1])
        hsd_rows.append(dict(n=n,offset=offset,reference=reference,observed=observed))
output=dict(python=platform.python_version(),arch=platform.machine(),
    numpy=np.__version__,scipy=scipy.__version__,
    range_summary=summarize(rows),
    range_by_df={x:summarize([r for r in rows if r["df"]==x]) for x in ["5","30","120","1000","inf"]},
    hsd_summary=summarize(hsd_rows),
    range_results=rows,hsd_results=hsd_rows)
print(json.dumps(output,indent=2,sort_keys=True))

```
