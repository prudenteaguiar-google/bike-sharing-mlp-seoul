"""
Step 2: prepares the Seoul Bike Sharing Demand data for the network.

Writes files in the SAME format as the Washington preprocessing, so that
03_train_network.py runs with no change at all. The design was recorded in
docs/decision_log.md (entry of 30/11/2026) before any training.

Rules
-----
* Hours with the system closed (Functioning Day = No, zero count) are treated as
  MISSING hours: they are neither targets nor lags.
* An hour is a target if the system was open in it and in the lags t-1, t-2, t-3,
  t-24 and t-168 (looked up by the clock). The filter also applies to scenario A.
* Training (walk-forward): up to 14/09/2018. Final test: from 15/09/2018 onwards,
  without the held-out week. Held-out week: 19 to 25/11/2018 (Monday to Sunday).
* Inputs are written encoded and NOT normalized; the network recomputes the Z-score
  and the min-max with the training part of each fold. scale.txt keeps the values
  of the full training set.

Column names
------------
The same as in Washington when the information is the same (hour_*, weekday_*,
holiday, working_day, month_sin, month_cos, season_*, cnt_lag_*), so that the
ablation groups work through the 'remove' parameter. The weather columns are
Seoul's own and are removed by name.

Usage
-----
    python 02_prepare_seoul.py --scenario A
    python 02_prepare_seoul.py --scenario B
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_FILE = ROOT / "data" / "raw" / "SeoulBikeData.csv"

TARGET_MIN, TARGET_MAX = 0.1, 0.9
LAGS = (1, 2, 3, 24, 168)
CUTOFF = pd.Timestamp("2018-09-15")                    # start of the final test
WEEK = (pd.Timestamp("2018-11-19"), pd.Timestamp("2018-11-26"))   # [start, end)

# continuous weather (Z-score), split into the two ablation groups
WEATHER = ["temp", "humidity", "wind", "dew_point", "solar_radiation"]
PRECIP = ["rainfall", "snowfall", "visibility"]
SEASONS = {"Spring": 1, "Summer": 2, "Autumn": 3, "Winter": 4}


def load() -> pd.DataFrame:
    d = pd.read_csv(RAW_FILE, encoding="latin1")
    d.columns = ["date", "cnt", "hr", "temp", "humidity", "wind", "visibility",
                 "dew_point", "solar_radiation", "rainfall", "snowfall", "season",
                 "holiday_txt", "functioning"]
    d["datetime"] = pd.to_datetime(d["date"], dayfirst=True) + pd.to_timedelta(d["hr"], unit="h")
    d = d.sort_values("datetime").reset_index(drop=True)
    if not (d["datetime"].diff().dropna() == pd.Timedelta(hours=1)).all():
        sys.exit("the data should have every hour in sequence")
    d["open"] = d["functioning"] == "Yes"
    # closed hour = missing hour: it leaves the series used for the lags
    series = d.loc[d["open"]].set_index("datetime")["cnt"]
    for h in LAGS:
        d[f"cnt_lag_{h}h"] = (d["datetime"] - pd.Timedelta(hours=h)).map(series)
    return d


def one_hot(values: pd.Series, categories, prefix: str) -> pd.DataFrame:
    cat = pd.Categorical(values, categories=categories)
    return pd.get_dummies(cat, prefix=prefix, dtype=float).set_index(values.index)


def features(d: pd.DataFrame, with_lags: bool) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    weekday = (d["datetime"].dt.dayofweek + 1) % 7          # 0 = Sunday, as in Washington
    X["holiday"] = (d["holiday_txt"] == "Holiday").astype(float)
    X["working_day"] = ((weekday.between(1, 5)) & (X["holiday"] == 0)).astype(float)
    month = d["datetime"].dt.month
    X["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    X["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    parts = [X,
             one_hot(d["hr"], range(24), "hour"),
             one_hot(weekday, range(7), "weekday"),
             one_hot(d["season"].map(SEASONS), range(1, 5), "season"),
             d[WEATHER + PRECIP].astype(float)]
    if with_lags:
        parts.append(d[[f"cnt_lag_{h}h" for h in LAGS]].astype(float))
    return pd.concat(parts, axis=1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Prepares the Seoul data for the network.")
    p.add_argument("--scenario", choices=("A", "B"), required=True)
    a = p.parse_args()
    dest = ROOT / f"data_seoul_{a.scenario}"

    d = load()
    print(f"Records: {len(d)}  ({d['datetime'].min()} to {d['datetime'].max()})")
    print(f"Hours with the system closed: {int((~d['open']).sum())}")
    complete = d[[f"cnt_lag_{h}h" for h in LAGS]].notna().all(axis=1)
    eligible = d["open"] & complete
    print(f"Open hours without the 5 lags: {int((d['open'] & ~complete).sum())}")
    d = d[eligible].reset_index(drop=True)
    print(f"Eligible hours:                {len(d)}  (first {d['datetime'].min()})")

    X = features(d, a.scenario == "B")
    zscore = [c in WEATHER + PRECIP or c.startswith("cnt_lag_") for c in X.columns]
    y = d["cnt"].to_numpy(dtype=float)
    dt = d["datetime"]
    week = ((dt >= WEEK[0]) & (dt < WEEK[1])).to_numpy()
    idx_tr = np.flatnonzero((dt < CUTOFF).to_numpy())
    idx_te = np.flatnonzero((dt >= CUTOFF).to_numpy() & ~week)
    idx_week = np.flatnonzero(week)
    print(f"Training:    {len(idx_tr)} h  {dt.iloc[idx_tr[0]]} to {dt.iloc[idx_tr[-1]]}")
    print(f"Final test:  {len(idx_te)} h  {dt.iloc[idx_te[0]]} to {dt.iloc[idx_te[-1]]} (without the week)")
    print(f"Week:        {len(idx_week)} h  {dt.iloc[idx_week[0]]} to {dt.iloc[idx_week[-1]]}")

    Xv = X.to_numpy(dtype=float)
    constant = [c for c in X.columns if X[c].iloc[idx_tr].nunique() == 1]
    if constant:
        sys.exit(f"constant inputs in training: {constant}")
    cols_z = [c for c, z in zip(X.columns, zscore) if z]
    jz = [j for j, z in enumerate(zscore) if z]
    mean = Xv[np.ix_(idx_tr, jz)].mean(axis=0)
    std = Xv[np.ix_(idx_tr, jz)].std(axis=0)
    std[std == 0] = 1.0
    lo, hi = float(y[idx_tr].min()), float(y[idx_tr].max())
    ceiling = hi + ((1 - TARGET_MAX) / (TARGET_MAX - TARGET_MIN)) * (hi - lo)
    print(f"Inputs: {X.shape[1]}  ({sum(zscore)} with Z-score)")
    print(f"Target in training: min {lo:.0f}, max {hi:.0f}; sigmoid ceiling {ceiling:.1f}")
    for name, idx in (("final test", idx_te), ("week", idx_week)):
        print(f"  {name}: max {y[idx].max():.0f}, hours above the ceiling: {int((y[idx] > ceiling).sum())}")

    dest.mkdir(parents=True, exist_ok=True)
    for pref, idx in (("train", idx_tr), ("test", idx_te), ("week", idx_week)):
        np.savetxt(dest / f"{pref}_inputs.txt", Xv[idx], fmt="%.6f", delimiter=" ")
        np.savetxt(dest / f"{pref}_outputs.txt", y[idx].reshape(-1, 1), fmt="%d")
    with open(dest / "columns.txt", "w", encoding="utf-8") as f:
        f.write("# index name zscore(1=yes, 0=stays at 0/1 or sine/cosine)\n")
        for j, (c, z) in enumerate(zip(X.columns, zscore)):
            f.write(f"{j} {c} {int(z)}\n")
    with open(dest / "scale.txt", "w", encoding="utf-8") as f:
        f.write("# parameters of the full training set (used by the final models)\n")
        f.write(f"# derived only from the {len(idx_tr)} training hours "
                f"({dt.iloc[idx_tr[0]]:%Y-%m-%d} to {dt.iloc[idx_tr[-1]]:%Y-%m-%d})\n")
        f.write(f"scenario {a.scenario}\nprotocol seoul\ntarget_name cnt\n")
        f.write(f"target_lo {lo:.12f}\ntarget_hi {hi:.12f}\n")
        f.write(f"target_min {TARGET_MIN}\ntarget_max {TARGET_MAX}\n")
        f.write(f"n_train {len(idx_tr)}\nn_test {len(idx_te)}\nn_week {len(idx_week)}\n")
        f.write("final_week 2018-11-19 2018-11-25\n# variable mean std\n")
        for c, m, s in zip(cols_z, mean, std):
            f.write(f"var {c} {m:.12f} {s:.12f}\n")
    for file, parts in (("series.txt", (("train", idx_tr), ("test", idx_te))),
                        ("week_series.txt", (("week", idx_week),))):
        with open(dest / file, "w", encoding="utf-8") as f:
            f.write("# datetime cnt hr workingday cnt_yesterday split\n")
            for split, idx in parts:
                for i in idx:
                    f.write(f"{dt.iloc[i]:%Y-%m-%dT%H} {int(y[i])} {int(d['hr'].iloc[i])} "
                            f"{int(X['working_day'].iloc[i])} {int(d['cnt_lag_24h'].iloc[i])} {split}\n")

    checks = [
        ("training + test + week = eligible", len(idx_tr) + len(idx_te) + len(idx_week) == len(d)),
        ("week with 168 h", len(idx_week) == 168),
        ("test and week after training", idx_te[0] > idx_tr[-1] and idx_week[0] > idx_tr[-1]),
        ("no missing values", not np.isnan(Xv).any()),
        ("chronological order", dt.is_monotonic_increasing),
        ("no closed hour as target", bool(d["open"].all()) and bool((y > 0).all())),
    ]
    print("\nChecks:")
    for name, ok in checks:
        print(f"  {name:<40} [{'OK' if ok else 'FAILED'}]")
    print(f"\nWritten to {dest}")


if __name__ == "__main__":
    main()
