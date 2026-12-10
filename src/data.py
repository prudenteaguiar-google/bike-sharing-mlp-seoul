"""Loading, input features and splitting of the Bike Sharing dataset (hour.csv).

Keeps the decisions about the data in a single place, so that the exploratory analysis
and the preprocessing use exactly the same preparation.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HOUR_FILE = ROOT / "data" / "raw" / "hour.csv"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"

TARGET = "cnt"
# casual + registered = cnt: using them as inputs would hand the answer to the network.
FORBIDDEN_COLUMNS = ["casual", "registered"]

# Final fraction of the series held out for the final test. It never takes part
# in training, in the normalization or in the walk-forward validation.
HOLDOUT_FRACTION = 0.15

# Week of the final validation (Monday to Sunday, inclusive dates): the last
# complete typical week of the dataset. The following week onwards is Christmas and New Year,
# with demand far below normal. It stays out of training, of the normalization, of the
# walk-forward validation and of the final test; it is predicted only once, at the end.
FINAL_WEEK = ("2012-12-10", "2012-12-16")

# Lags of scenario B, in hours: the last 3 hours, the same hour yesterday
# and the same hour last week.
LAGS = (1, 2, 3, 24, 168)

# Continuous calendar and weather features, the only ones that get a Z-score.
# The one-hot and binary columns stay at 0/1.
CONTINUOUS = ["temp", "atemp", "hum", "windspeed"]


def load() -> pd.DataFrame:
    """Reads hour.csv, creates the date-and-time column and ensures chronological order."""
    df = pd.read_csv(HOUR_FILE, parse_dates=["dteday"])
    df["datetime"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df.sort_values("datetime").reset_index(drop=True)


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Adds cnt from h hours before, looked up by date and time.

    The dataset has missing hours (165), so "the previous row" is not always
    "the previous hour". Looking up by the clock, a lag that falls on a missing
    hour becomes NaN instead of silently taking the wrong hour.
    """
    df = df.copy()
    series = df.set_index("datetime")[TARGET]
    for h in LAGS:
        df[f"cnt_lag_{h}h"] = (df["datetime"] - pd.Timedelta(hours=h)).map(series)
    return df


def recent_mean(datetimes, hours: int = 168) -> np.ndarray:
    """Mean cnt over the `hours` hours BEFORE each date and time (exp15).

    Also by the clock: the series is reindexed hour by hour, the missing hours
    are left out of the mean (they do not count as zero), and the predicted hour never enters
    (the window ends 1 h before, like the 1 h lag of scenario B). It is the "recent
    level" of the system, known at prediction time.
    """
    df = load()
    series = df.set_index("datetime")[TARGET].astype(float)
    complete = series.reindex(pd.date_range(series.index[0], series.index[-1], freq="h"))
    mean = complete.rolling(hours, min_periods=1).mean().shift(1)
    target = pd.to_datetime(pd.Series(datetimes), format="%Y-%m-%dT%H")
    values = mean.reindex(target).to_numpy()
    if np.isnan(values).any():
        raise ValueError("hour without a recent mean (outside the start of the series?)")
    return values


def _one_hot(series: pd.Series, categories, prefix: str) -> pd.DataFrame:
    # Fixed categories: every set gets the same columns, even
    # when a rare category (e.g. weathersit = 4) does not appear in one of them.
    cat = pd.Categorical(series, categories=categories)
    return pd.get_dummies(cat, prefix=prefix, dtype=float).set_index(series.index)


def make_features(df: pd.DataFrame, with_lags: bool = False) -> pd.DataFrame:
    """Builds the input matrix only with information known at prediction time.

    Left out: cnt (target), casual and registered (they add up to the target), instant (index)
    and dteday (the date enters decomposed into year, month, weekday and hour).
    """
    X = pd.DataFrame(index=df.index)
    X["year_2012"] = df["yr"].astype(float)
    X["holiday"] = df["holiday"].astype(float)
    X["working_day"] = df["workingday"].astype(float)

    # Month is cyclic (December is a neighbour of January): sine and cosine preserve this.
    X["month_sin"] = np.sin(2 * np.pi * (df["mnth"] - 1) / 12)
    X["month_cos"] = np.cos(2 * np.pi * (df["mnth"] - 1) / 12)

    # Hour as one-hot: the daily profile has two peaks (going to and leaving work),
    # which an ordinal encoding or sine/cosine alone would represent poorly.
    parts = [
        X,
        _one_hot(df["hr"], range(24), "hour"),
        _one_hot(df["weekday"], range(7), "weekday"),
        _one_hot(df["season"], range(1, 5), "season"),
        _one_hot(df["weathersit"], range(1, 5), "weather"),
        df[CONTINUOUS].astype(float),
    ]
    if with_lags:
        parts.append(df[lag_columns()].astype(float))
    return pd.concat(parts, axis=1)


def lag_columns() -> list[str]:
    return [f"cnt_lag_{h}h" for h in LAGS]


def holdout_split(n: int) -> int:
    """Index of the cut: samples [0, cut) are training, [cut, n) are the final test."""
    return n - int(round(n * HOLDOUT_FRACTION))


def in_final_week(datetime: pd.Series) -> pd.Series:
    """True for the hours of the final validation week."""
    start = pd.Timestamp(FINAL_WEEK[0])
    end = pd.Timestamp(FINAL_WEEK[1]) + pd.Timedelta(days=1)
    return (datetime >= start) & (datetime < end)
