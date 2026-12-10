"""
Seoul against Washington on the same measures (RQ1 and RQ2/H3).

Reads only results already written; trains nothing and does not touch the held-out week.
The Seoul figures are computed here from results_*/. The Washington figures are fixed
constants copied from the Washington study (input ablation table and final-test
predictions of its final networks), because its raw results are not part of this
repository.

For Seoul, on the final test and on the held-out week:
  * RMSE, MAE, bias and RMSE relative to the observed mean (comparable between
    systems with different demand levels);
  * hours above the sigmoid ceiling and above the training maximum;
  * bias and RMSE by band of demand, as fractions of the training maximum
    (<25%, 25-50%, 50-75%, 75-100%, >100%), and by month.

Usage:
    python compare_with_washington.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BANDS = (0.0, 0.25, 0.50, 0.75, 1.0, np.inf)

# Validation RMSE change when a group is removed (%, positive = the group helps) and class.
# Washington: input ablation of the Washington study (standard and Xin protocols).
ABLATION = [  # group, Washington standard, Washington Xin, Seoul result folder
    ("all past demand", "+66.0 important", "+52.2 important", "s02_no_demand"),
    ("recent demand (t-1..t-3)", "+60.0 important", "+53.7 important", "s02_no_recent_demand"),
    ("hour of day", "+28.3 important", "+28.5 important", "s02_no_hour"),
    ("day type", "+2.9 important", "+1.6 dispensable", "s02_no_day_type"),
    ("day of week", "+5.5 important", "+2.3 dispensable", "s02_no_weekday"),
    ("seasonal lags (t-24, t-168)", "+4.6 important", "+1.3 dispensable", "s02_no_lagged_demand"),
    ("categorical weather / precipitation (1)", "+6.9 important", "+7.2 important", "s02_no_precipitation"),
    ("continuous weather", "-0.6 dispensable", "-2.6 harmful", "s02_no_weather"),
    ("annual seasonality (month, season)", "-5.0 harmful", "-5.5 harmful", "s02_no_annual_seasonality"),
]

# Washington final test (predictions of the final networks of the Washington study)
WASHINGTON_TEST = {
    "Xin protocol (2012)": dict(hours=8438, above_max="467 (5.5%)", bias="-28.3 (-11.9%)",
                                months="-8% to -16%, all negative", rel_rmse=0.279, r2=0.901,
                                sq_err_above_max="52.9%"),
    "standard protocol": dict(hours=2349, above_max="0", bias="-5.9 (-2.5%)",
                              months="-3.5% to +0.2%", rel_rmse=0.164, r2=0.967, sq_err_above_max="-"),
}


def read(file: Path):
    with file.open(encoding="utf-8") as f:
        L = list(csv.DictReader(f))
    return ([r["datetime"] for r in L], np.array([float(r["actual"]) for r in L]),
            np.array([float(r["predicted"]) for r in L]))


def scale(folder: Path):
    v = {}
    for line in (folder / "scale.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) == 2 and p[0] in ("target_lo", "target_hi", "target_min", "target_max"):
            v[p[0]] = float(p[1])
    ceiling = v["target_hi"] + (1 - v["target_max"]) / (v["target_max"] - v["target_min"]) * (
        v["target_hi"] - v["target_lo"])
    return v["target_hi"], ceiling


def summary(name, y, p, hi, ceiling):
    e = p - y
    rmse = np.sqrt((e ** 2).mean())
    print(f"  {name:<11} {len(y):>5} h  observed mean {y.mean():7.1f}  RMSE {rmse:7.2f}  "
          f"MAE {np.abs(e).mean():7.2f}  bias {e.mean():+7.2f} ({e.mean() / y.mean():+.1%})  "
          f"RMSE/mean {rmse / y.mean():.3f}  R² {1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}")
    print(f"  {'':<11} max observed {y.max():.0f}, max forecast {p.max():.0f}; hours > training max "
          f"{int((y > hi).sum())}, > ceiling {int((y > ceiling).sum())}")


def bands(y, p, hi):
    e = p - y
    tot = (e ** 2).sum()
    print(f"    {'band (x training max)':<23}{'hours':>7}{'RMSE':>9}{'bias':>9}{'bias %':>8}{'% sq. err.':>11}")
    for a, b in zip(BANDS[:-1], BANDS[1:]):
        m = (y >= a * hi) & (y < b * hi)
        if not m.any():
            continue
        label = f"{a:.2f}-{b:.2f}" if np.isfinite(b) else f"> {a:.2f}"
        print(f"    {label:<23}{int(m.sum()):>7}{np.sqrt((e[m] ** 2).mean()):>9.1f}{e[m].mean():>+9.1f}"
              f"{e[m].mean() / y[m].mean():>+8.1%}{(e[m] ** 2).sum() / tot:>11.1%}")


def months(dt, y, p):
    e = p - y
    ms = np.array([d[:7] for d in dt])
    print(f"    {'month':<10}{'hours':>7}{'obs. mean':>11}{'RMSE':>9}{'bias':>9}{'bias %':>8}")
    for mo in sorted(set(ms)):
        m = ms == mo
        print(f"    {mo:<10}{int(m.sum()):>7}{y[m].mean():>11.1f}{np.sqrt((e[m] ** 2).mean()):>9.1f}"
              f"{e[m].mean():>+9.1f}{e[m].mean() / y[m].mean():>+8.1%}")


def seoul_delta(name: str) -> float:
    def mean_rmse(n):
        with (ROOT / f"results_{n}" / "runs.csv").open(encoding="utf-8") as f:
            return np.mean([float(r["rmse"]) for r in csv.DictReader(f)])
    base = mean_rmse("s01_B")
    return 100 * (mean_rmse(name) - base) / base


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print("RQ1 -- validation RMSE change when the group is removed (%; classes from compare_seoul.py)")
    print(f"  {'group':<42}{'Washington std.':>20}{'Washington Xin':>20}{'Seoul Δ%':>10}")
    for g, ws, wx, s in ABLATION:
        print(f"  {g:<42}{ws:>20}{wx:>20}{seoul_delta(s):>+10.1f}")
    print("  (1) Washington: weathersit, 4 categories. Seoul: rainfall, snowfall, visibility.")

    print("\nRQ2 / H3 -- Washington final test (fixed values from the Washington study)")
    for k, v in WASHINGTON_TEST.items():
        print(f"  {k}: " + ", ".join(f"{a} {b}" for a, b in v.items()))

    hi, ceiling = scale(ROOT / "data_seoul_B")
    print(f"\nSeoul (52-14-1)  (training max {hi:.0f}, sigmoid ceiling {ceiling:.0f})")
    dt, y, p = read(ROOT / "results_s01_B" / "test_predictions.csv")
    summary("final test", y, p, hi, ceiling)
    bands(y, p, hi)
    months(dt, y, p)
    dt, y, p = read(ROOT / "results_held_out_week_s01_B" / "week_predictions.csv")
    summary("week", y, p, hi, ceiling)


if __name__ == "__main__":
    main()
