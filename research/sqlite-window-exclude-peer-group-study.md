# SQLite window exclusions for timestamp-batched historical features

**Independent reproducibility study · 30 December 2026**

## Question

When all observations bearing the same timestamp arrive simultaneously (and their outcomes are unavailable until after scoring), does excluding only the current row produce a strictly historical feature? This is a SQL semantics audit, not an SQLite defect report.

## Method

Python 3.12.16, SQLite 3.55.0; fixed seed 20261230. Construct 288 synthetic fixtures with three cohorts, 1/3/12 timestamps, 1/2/5/12 rows per cohort-timestamp, 0/20/70% independently missing observations, and eight trials per setting. The cumulative GROUPS frame includes groups up to the current timestamp. Compare COUNT(*), COUNT(y), and SUM(y) under four exclusion modes with an independently enumerated Python oracle. Empty or all-null SUM is represented as NULL, not zero. Repeat the complete experiment and compare output bytes.

## Results

All 276,480 aggregate comparisons agreed with the oracle across 23,040 rows; both executions returned identical results.

| Observation | Count |
|---|---:|
| Current-row exclusion still includes same-timestamp rows | 21,888 |
| Current-row exclusion still includes non-null same-timestamp outcomes | 20,613 |
| Sums differ between current-row and group exclusion | 20,566 |
| Strict historical frame is empty | 4,320 |

In this deliberately balanced stress grid, 95.0% of rows retained at least one same-timestamp peer under current-row exclusion. This is not an estimate of real-world frequency. Group exclusion removes everyone sharing the current timestamp when the ORDER BY expression is only that timestamp; another tie-breaking column changes peer membership. Excluding ties instead retains the current row, which is also inappropriate when its outcome is not yet available. If the feature is genuinely available at scoring time, including it may be legitimate. For strict historical aggregates, explicitly match the window's ordering and exclusion semantics to the data availability model.

Controls include singleton batches, empty history, null values, signed integer outcomes, multiple independent partitions and both narrow and larger time grids. No production datasets, real-world forecasting accuracy, performance benchmarking, upstream changes or endorsements are claimed.

Reference: [SQLite window functions, section 2.2.3](https://sqlite.org/windowfunctions.html#the_exclude_clause).

## Reproduction

Save the following as audit.py and run twice using the stated Python/SQLite versions. Standard library only.

```python
"""Independent SQLite window EXCLUDE audit; synthetic data only."""
import json, random, sqlite3, sys
from collections import Counter
from pathlib import Path

MODES = ("NO OTHERS", "CURRENT ROW", "GROUP", "TIES")
rng = random.Random(20261230)
counts = Counter()
illustration = {}
db = sqlite3.connect(":memory:")
db.execute("create table observations(id integer primary key, cohort integer, ts integer, y integer)")
for n_times in (1, 3, 12):
    for batch in (1, 2, 5, 12):
        for missing in (0, 0.2, 0.7):
            for trial in range(8):
                data=[]
                for cohort in range(3):
                    for ts in range(n_times):
                        for _ in range(batch):
                            y = None if rng.random() < missing else rng.randrange(-30, 60)
                            data.append((len(data), cohort, ts, y))
                db.execute("delete from observations")
                db.executemany("insert into observations values(?,?,?,?)",data)
                modes={}
                for mode in MODES:
                    frame=f"partition by cohort order by ts groups between unbounded preceding and current row exclude {mode}"
                    result=db.execute(f"select id, count(*) over ({frame}), count(y) over ({frame}), sum(y) over ({frame}) from observations order by id").fetchall()
                    modes[mode]=result
                    assert len(result)==len(data)
                    for row, (identifier,n,nn,total) in zip(data,result):
                        i,c,t,y=row
                        eligible=[z for z in data if z[1]==c and z[2]<=t]
                        if mode=="CURRENT ROW":
                            eligible=[z for z in eligible if z[0]!=i]
                        elif mode=="GROUP":
                            eligible=[z for z in eligible if z[2]!=t]
                        elif mode=="TIES":
                            eligible=[z for z in eligible if z[2]!=t or z[0]==i]
                        ys=[z[3] for z in eligible if z[3] is not None]
                        assert identifier==i
                        assert (n,nn,total)==(len(eligible),len(ys),sum(ys) if ys else None),(row, mode, result)
                        counts["exact_aggregate_checks"]+=3
                        if mode=="GROUP" and n==0: counts["strict_historical_empty"]+=1
                for current,strict in zip(modes["CURRENT ROW"],modes["GROUP"]):
                    counts["rows"]+=1
                    if current[1]>strict[1]: counts["same_timestamp_rows_in_current_row"]+=1
                    if current[2]>strict[2]: counts["same_timestamp_non_nulls_in_current_row"]+=1
                    if current[3]!=strict[3]: counts["different_sums"]+=1
                counts["fixtures"]+=1
db.close()
out={"python":sys.version.split()[0],"sqlite":sqlite3.sqlite_version,"seed":20261230,**counts}
print(json.dumps(out,indent=2,sort_keys=True))

```

## Replay output

```json
{
  "different_sums": 20566,
  "exact_aggregate_checks": 276480,
  "fixtures": 288,
  "python": "3.12.16",
  "rows": 23040,
  "same_timestamp_non_nulls_in_current_row": 20613,
  "same_timestamp_rows_in_current_row": 21888,
  "seed": 20261230,
  "sqlite": "3.55.0",
  "strict_historical_empty": 4320
}
```
