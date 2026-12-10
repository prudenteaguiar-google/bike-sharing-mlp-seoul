"""
Step 4: hour-by-hour forecast of the held-out week, 19 to 25/11/2018.

Same logic as 04_final_validation.py of the Washington study; only the output folder
and a guard that refuses data that are not Seoul's change.

Runs ONE SINGLE TIME, with the configuration closed by walk-forward validation
(full B, 52-14-1; see docs/decision_log.md). It was run on 01/12/2026 and its output
is in results_held_out_week_s01_B/; running it again after looking at the result and
changing the network would turn the week into training.

What it simulates
-----------------
The network "going into production" on Monday 19/11/2018: the models are trained
with ALL eligible hours before that date (training + final test up to 18/11), with
the normalization fitted on those same data, and forecast the 168 hours of the week.
The final-test hours after the week (26 to 30/11) are not used. Each hour is
forecast with the actual rentals of the previous hours (one hour ahead).

Output
------
results_held_out_week_<experiment>/
    report.txt             metrics, comparison with the references, summary by day
    week_predictions.csv   the 168 hours: actual, predicted, spread across models, references

Usage
-----
    python 04_held_out_week.py --params params_s01_B.txt
"""

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np

import params as P

net = importlib.import_module("03_train_network")
Scale, metrics = net.Scale, net.metrics
mean_reference, read_series = net.mean_reference, net.read_series

ROOT = Path(__file__).parent
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# a "hit" for an hour: error of up to 20% of the actual value, in the hours with at least 20
# rentals (same criterion as Washington)
REL_TOLERANCE, MIN_RENTALS = 0.20, 20


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Seoul: forecast of the held-out week.")
    P.add_arguments(p)
    p.add_argument("--repeat", action="store_true",
                   help="allows running again when the results folder already exists")
    cli = vars(p.parse_args())
    repeat = cli.pop("repeat")
    params_file = P.file_path(cli.pop("params"))
    values, origin = P.resolve(cli, params_file)
    a = argparse.Namespace(**values)

    folder = ROOT / a.data
    sc_file = net.read_key_value(folder / "scale.txt")
    if sc_file.get("protocol") != "seoul":
        sys.exit(f"{folder} is not a Seoul data folder (protocol seoul in scale.txt).")
    exp_name = params_file.stem.removeprefix("params_")
    dest = ROOT / f"results_held_out_week_{exp_name}"
    if dest.exists() and not repeat:
        sys.exit(f"{dest.name} already exists: the held-out week runs one single time.\n"
                 f"Use --repeat only if there is a reason recorded in the decision log.")

    X_tr, y_tr, X_te, y_te, names, zscore = net.load(folder)
    X_week = np.loadtxt(folder / "week_inputs.txt", ndmin=2)
    keep = net.kept_columns(a, names)
    X_tr, X_te, X_week, zscore = X_tr[:, keep], X_te[:, keep], X_week[:, keep], zscore[keep]
    names = [n for n, f in zip(names, keep) if f]
    y_week = np.loadtxt(folder / "week_outputs.txt", ndmin=1)
    series = read_series(folder / "series.txt")
    week_series = read_series(folder / "week_series.txt")
    week_start = week_series["datetime"][0]
    if len(y_week) != 168 or not week_start.startswith("2018-11-19T00"):
        sys.exit("the held-out week should have 168 h starting at 2018-11-19T00")

    # everything before the week: training + final test up to 18/11
    X_prev = np.vstack([X_tr, X_te])
    y_prev = np.concatenate([y_tr, y_te])
    before = np.array([d < week_start for d in series["datetime"]])
    X_prev, y_prev = X_prev[before], y_prev[before]

    # combined series (previous + week) for the references
    comb = {k: np.concatenate([np.asarray(series[k])[before], np.asarray(week_series[k])])
            for k in ("cnt", "hr", "working_day", "yesterday")}
    idx_prev = np.arange(len(y_prev))
    idx_week = np.arange(len(y_prev), len(y_prev) + len(y_week))
    ref_mean = mean_reference(comb, idx_prev, idx_week)
    ref_yest = week_series["yesterday"]

    n_in = X_prev.shape[1]
    n_hid = -(-(n_in + 1) // 2) if a.hidden == "auto" else int(a.hidden)
    scenario = sc_file.get("scenario", "?")

    print("=" * 80)
    print(f"SEOUL, HELD-OUT WEEK -- {week_series['datetime'][0][:10]} to "
          f"{week_series['datetime'][-1][:10]}  |  {exp_name}, scenario {scenario}, "
          f"{n_in}-{n_hid}-1")
    print("=" * 80)
    for line in P.summary_lines(vars(a), origin, params_file):
        print(line)
    print(f"\nTraining of the models: {len(y_prev)} hours, from {series['datetime'][0]} to "
          f"the day before the week")

    dates_prev = [d for d, ok in zip(series["datetime"], before) if ok]
    B_prev, base_idx = net.target_bases(a, names, X_prev, dates_prev)
    B_week, _ = net.target_bases(a, names, X_week, week_series["datetime"])
    sc = Scale(zscore, sc_file["target_min"], net.target_max(a, sc_file), base_idx).fit(
        X_prev, y_prev, B_prev)
    Xn_prev, Yn_prev, Xn_week = sc.inputs(X_prev), sc.target(y_prev, B_prev), sc.inputs(X_week)

    predictions = []
    for run in range(1, a.runs + 1):
        seed = a.seed + 800000 + run
        t0 = time.perf_counter()
        model, *_ = net.train_model(a, n_in, n_hid, 1, seed, Xn_prev, Yn_prev,
                                    names.index("working_day") if "working_day" in names else None)
        pred = sc.inverse(net.predict(model, Xn_week, Xn_prev), B_week)
        predictions.append(pred)
        m = metrics(y_week, pred)
        print(f"  model {run:>2}: RMSE {m['rmse']:7.2f}  MAE {m['mae']:7.2f}  "
              f"({time.perf_counter() - t0:.1f} s)", flush=True)

    predictions = np.asarray(predictions)
    pred = predictions.mean(axis=0)
    std = predictions.std(axis=0, ddof=1) if len(predictions) > 1 else np.zeros_like(pred)
    m = metrics(y_week, pred, ref_mean, ref_yest)
    m_mean, m_yest = metrics(y_week, ref_mean), metrics(y_week, ref_yest)
    ind = np.sqrt(((predictions - y_week) ** 2).mean(axis=1))

    relevant = y_week >= MIN_RENTALS
    hits = np.abs(pred - y_week)[relevant] <= REL_TOLERANCE * y_week[relevant]

    L = [f"SEOUL, HELD-OUT WEEK -- {exp_name}, scenario {scenario}, topology {n_in}-{n_hid}-1",
         f"Week: {week_series['datetime'][0]} to {week_series['datetime'][-1]} (168 h)",
         f"Models: {a.runs}, trained with {len(y_prev)} hours before the week",
         "", f"{'Predictor':<32}{'RMSE':>9}{'MAE':>9}{'R2':>8}"]
    for name, mm in ((f"network (mean of the {a.runs})", m), ("ref: hour x working-day mean", m_mean),
                     ("ref: same hour yesterday", m_yest)):
        L.append(f"{name:<32}{mm['rmse']:>9.2f}{mm['mae']:>9.2f}{mm['r2']:>8.3f}")
    L.append(f"\nIndividual networks: RMSE {ind.mean():.2f} +/- {ind.std(ddof=1):.2f}")
    L.append(f"Bias (predicted - actual): {(pred - y_week).mean():+.2f}")
    L.append(f"U vs hour x working-day mean: {m['u_mean']:.3f}   U vs yesterday: {m['u_seasonal']:.3f}")
    L.append(f"Hours with error <= {REL_TOLERANCE:.0%} of actual (among the {int(relevant.sum())} "
             f"with >= {MIN_RENTALS} rentals): {int(hits.sum())} ({hits.mean():.1%})")

    L.append(f"\nBY DAY\n{'Day':<16}{'Actual':>8}{'Predicted':>10}{'Error %':>9}{'MAE':>8}{'Peak act.':>11}"
             f"{'Peak pred':>11}")
    for d in range(7):
        s = slice(d * 24, d * 24 + 24)
        actual_d, pred_d = y_week[s].sum(), pred[s].sum()
        L.append(f"{week_series['datetime'][d * 24][:10]} {DAYS[d]:<5}{actual_d:>8.0f}{pred_d:>10.0f}"
                 f"{(pred_d - actual_d) / actual_d:>+9.1%}{np.abs(pred[s] - y_week[s]).mean():>8.1f}"
                 f"{y_week[s].max():>11.0f}{pred[s].max():>11.0f}")
    text = "\n".join(L)
    print("\n" + text)

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "report.txt").write_text(text + "\n", encoding="utf-8")
    with open(dest / "week_predictions.csv", "w", encoding="utf-8") as f:
        f.write("datetime,actual,predicted,std_models,ref_hour_mean,ref_yesterday\n")
        for i, dt in enumerate(week_series["datetime"]):
            f.write(f"{dt},{y_week[i]:.0f},{pred[i]:.3f},{std[i]:.3f},{ref_mean[i]:.3f},"
                    f"{ref_yest[i]:.0f}\n")
    print(f"\nWritten to {dest}")


if __name__ == "__main__":
    main()
