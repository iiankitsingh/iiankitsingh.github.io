# Calendar-day versus 24-hour resampling across daylight-saving transitions

Independent reproducible data-science study | December 30, 2026

## Abstract

Calendar days do not always contain 24 elapsed hours. This experiment independently verifies pandas time-series aggregation across daylight-saving transitions, including Australia's 30-minute transition on Lord Howe Island. It quantifies the reporting bias that results from assuming every civil day has 24 hours.

All 10,278 aggregate comparisons and 840 regular-series bin-count controls passed in two identical executions.

## Experimental design

- Five time zones: America/New_York, Europe/Berlin, Australia/Lord_Howe, Asia/Kolkata and UTC.
- Two seven-day observation windows per zone.
- Regular UTC sampling intervals of 15, 30 and 60 minutes.
- Complete and incomplete records, with incomplete scenarios independently deleting approximately 35% of timestamps and introducing approximately 15% missing measurements.
- Four deterministic replicates per configuration.
- Python's datetime and zoneinfo construct independent reference buckets with explicit local midnight boundaries. Integer-valued synthetic measurements permit exact aggregate comparisons.
- Local calendar-day resampling is compared with fixed 24-hour UTC buckets anchored at the beginning of each window.

## Results

| Measurement per execution | Result |
|---|---:|
| Scenarios | 240 |
| Retained observations | 77,534 |
| Local civil-day size/count/sum comparisons | 5,040 |
| Elapsed 24-hour size/count/sum comparisons | 5,238 |
| Complete-series civil-bin population checks | 840 |
| Civil bins with a different count than a nominal 24-hour day | 68 |

All comparisons passed.

For 15-minute observations and a hypothetical constant rate of one energy unit per elapsed hour:

| Time zone and transition | Elapsed hours | Readings | Bias if dividing daily energy by 24 |
|---|---:|---:|---:|
| New York, March 8 | 23 | 92 | −4.1667% |
| New York, November 1 | 25 | 100 | +4.1667% |
| Berlin, March 29 | 23 | 92 | −4.1667% |
| Berlin, October 25 | 25 | 100 | +4.1667% |
| Lord Howe, April 5 | 24.5 | 98 | +2.0833% |
| Lord Howe, October 4 | 23.5 | 94 | −2.0833% |
| Kolkata, both controls | 24 | 96 | 0% |
| UTC, both controls | 24 | 96 | 0% |

Dividing by the actual elapsed duration instead recovers the constant rate exactly in every complete 15-minute transition fixture.

## Reproduction

The following was executed twice with identical results using Python 3.12.16, pandas 2.2.3 and NumPy 2.3.5.

~~~python
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo
import sys, math
import numpy as np
import pandas as pd

UTC = timezone.utc
EVENTS = {
    "America/New_York": (date(2026,3,8), date(2026,11,1)),
    "Europe/Berlin": (date(2026,3,29), date(2026,10,25)),
    "Australia/Lord_Howe": (date(2026,4,5), date(2026,10,4)),
    "Asia/Kolkata": (date(2026,3,8), date(2026,11,1)),
    "UTC": (date(2026,3,8), date(2026,11,1)),
}
rng = np.random.default_rng(20261230)
scenario_count = rows = comparisons = elapsed_comparisons = 0
changed_counts = total_civil_bins = duration_counts = 0
records = []

def midnight(day, zone):
    return datetime.combine(day, time(), zone).astimezone(UTC)

def oracle(buckets, keys):
    data = {}
    for k,v in zip(keys,buckets):
        data.setdefault(k, []).append(v)
    result = {}
    for k, vals in data.items():
        present = [v for v in vals if not math.isnan(v)]
        result[k] = (len(vals), len(present),
                     float(sum(present)) if present else float("nan"))
    return result

def verify(series, freq, expected, key_func, origin="start_day"):
    rs = series.resample(freq, origin=origin, closed="left", label="left")
    agg = pd.DataFrame({"size":rs.size(), "count":rs.count(),
                        "sum":rs.sum(min_count=1)})
    assert len(agg) == len(expected)
    checks = 0
    for label, actual in agg.iterrows():
        key = key_func(label.to_pydatetime())
        assert key in expected
        ref = expected[key]
        assert actual["size"] == ref[0]
        assert actual["count"] == ref[1]
        assert (actual["sum"] == ref[2] or
                (pd.isna(actual["sum"]) and math.isnan(ref[2])))
        checks += 3
    return agg, checks

for zone_name, centers in EVENTS.items():
    zone = ZoneInfo(zone_name)
    for center in centers:
        days = [center + timedelta(days=i) for i in range(-3,4)]
        boundaries = [midnight(d,zone) for d in days] + [
            midnight(days[-1]+timedelta(days=1),zone)]
        start,end = boundaries[0],boundaries[-1]
        lengths = [(b-a).total_seconds()/3600
                   for a,b in zip(boundaries,boundaries[1:])]
        for step_min in (15,30,60):
            step = timedelta(minutes=step_min)
            instants = []
            cur = start
            while cur < end:
                instants.append(cur)
                cur += step
            for missing in (False, True):
                for repeat in range(4):
                    vals = rng.integers(-50,51,len(instants)).astype(float)
                    keep = (rng.random(len(instants)) >= .35 if missing
                            else np.ones(len(instants), dtype=bool))
                    if missing:
                        vals[rng.random(len(vals)) < .15] = np.nan
                    t = [d for d,k in zip(instants,keep) if k]
                    val = vals[keep].tolist()
                    local_keys = [d.astimezone(zone).date() for d in t]
                    elapsed_keys = [(d-start)//timedelta(days=1) for d in t]
                    local_ref = oracle(val,local_keys)
                    elapsed_ref = oracle(val,elapsed_keys)
                    assert len(local_ref)==7
                    s = pd.Series(val,index=pd.DatetimeIndex(t).tz_convert(zone_name))
                    civil,n1 = verify(s,"D",local_ref,lambda d:d.date())
                    elapsed,n2 = verify(s.tz_convert("UTC"),"24h",elapsed_ref,
                                       lambda d:(d-start)//timedelta(days=1),
                                       origin=pd.Timestamp(start))
                    scenario_count += 1
                    rows += len(t)
                    comparisons += n1
                    elapsed_comparisons += n2
                    if not missing:
                        ideal = [sum(a<=d<b for d in instants)
                                 for a,b in zip(boundaries,boundaries[1:])]
                        assert civil["size"].tolist()==ideal
                        duration_counts += 7
                        changed_counts += sum(x!=24*60//step_min for x in ideal)
                        total_civil_bins += 7
                        if step_min==15 and repeat==0:
                            actual = int(civil["size"].iloc[3])
                            assert actual == lengths[3]*4
                            energy = actual / 4
                            naive_rate = energy / 24
                            rate = energy / lengths[3]
                            assert rate == 1
                            records.append((zone_name,str(center),lengths[3],actual,
                                            100*(naive_rate-1),rate))
print("Python",sys.version.split()[0],"pandas",pd.__version__,"NumPy",np.__version__)
print("scenarios",scenario_count,"retained_rows",rows)
print("civil_size_count_sum_checks",comparisons)
print("elapsed_24h_size_count_sum_checks",elapsed_comparisons)
print("complete_series_civil_bin_count_checks",duration_counts)
print("civil_bins_different_from_24h_expected",changed_counts,"of",total_civil_bins)
print("zone, transition date, hours, 15-min readings, naive rate bias %, corrected rate")
for z,d,h,n,b,r in records:
    print(f"{z}, {d}, {h:.1f}, {n}, {b:+.6f}, {r:.1f}")
~~~

Observed output, identical in both successful executions:

~~~text
Python 3.12.16 pandas 2.2.3 NumPy 2.3.5
scenarios 240 retained_rows 77534
civil_size_count_sum_checks 5040
elapsed_24h_size_count_sum_checks 5238
complete_series_civil_bin_count_checks 840
civil_bins_different_from_24h_expected 68 of 840
zone, transition date, hours, 15-min readings, naive rate bias %, corrected rate
America/New_York, 2026-03-08, 23.0, 92, -4.166667, 1.0
America/New_York, 2026-11-01, 25.0, 100, +4.166667, 1.0
Europe/Berlin, 2026-03-29, 23.0, 92, -4.166667, 1.0
Europe/Berlin, 2026-10-25, 25.0, 100, +4.166667, 1.0
Australia/Lord_Howe, 2026-04-05, 24.5, 98, +2.083333, 1.0
Australia/Lord_Howe, 2026-10-04, 23.5, 94, -2.083333, 1.0
Asia/Kolkata, 2026-03-08, 24.0, 96, +0.000000, 1.0
Asia/Kolkata, 2026-11-01, 24.0, 96, +0.000000, 1.0
UTC, 2026-03-08, 24.0, 96, +0.000000, 1.0
UTC, 2026-11-01, 24.0, 96, +0.000000, 1.0
~~~

## Practical implications

Use local calendar-day grouping for civil-date business reports. Use UTC fixed-duration buckets when the analysis requires equal elapsed intervals. For rates normalized by civil-day duration, calculate elapsed hours between consecutive local midnights after converting those boundaries to UTC.

Missing observations are a separate concern: adjusting the denominator for daylight saving does not itself compensate for missing measurements. Check completeness and use a justified missing-data treatment before computing real-world rates.

## Limitations

The experiment uses synthetic integer-valued measurements, five time zones and one pandas version. The tested fixtures contain no completely empty bins. A final partial fixed-duration bucket can occur because the observation windows are bounded by local midnights. Results should not be generalized to irregular sampling, historical timezone changes, arbitrary local-midnight ambiguity, leap seconds, or production energy datasets. Timezone definitions depend on the installed timezone database.

This study demonstrates verified aggregation behavior and a practical reporting distinction, not a pandas software defect or an upstream contribution.
