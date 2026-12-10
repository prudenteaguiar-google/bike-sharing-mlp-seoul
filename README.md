# Hourly bike-sharing demand in Seoul: a replication with an unchanged MLP

This repository replicates a study of hourly bike-sharing demand forecasting, first carried out on the
Capital Bikeshare data (Washington, DC), on a second system: the **Seoul Bike Sharing Demand** data (UCI).
The network, the hyperparameters and the decision rules are transferred **without any re-tuning**.
The Washington study is at https://github.com/prudenteaguiar-google/bike-sharing-mlp; both are reported in
the article *Input Design versus Model Complexity in Hourly Bike-Sharing Forecasting: Evidence from
Washington and Seoul* (Prudente Aguiar and Bruno Clemente Guingo).

The study asks two questions:

- **RQ1:** does input formulation matter more than architecture?
- **RQ2:** does the level bias seen in Washington come from extrapolating beyond the training range?

The design, the decision rules and the hypotheses were recorded in [docs/decision_log.md](docs/decision_log.md)
before any training. The results are compared with Washington in
[docs/comparison_washington_seoul.md](docs/comparison_washington_seoul.md).

## Main results

| | Validation RMSE (walk-forward) | Final test RMSE / R² | Held-out week RMSE / R² |
|---|---|---|---|
| Full B, 52-14-1 (final configuration) | 166.44 ± 42.58 | 99.59 / 0.970 | 70.18 / 0.971 |
| A, without lagged demand (47-14-1) | 325.17 ± 82.32 | 211.21 | — |
| Naive: mean by hour × working day | — | 393.94 | 240.67 |
| Naive: same hour yesterday | — | 427.18 | 303.07 |

**RQ1 holds.** Recent demand is the most important input. Removing it raises the validation error by 98%
(54–60% in Washington). The hour of day comes second (+41%). No group is harmful in Seoul.

**One difference from Washington.** Month and season are only dispensable in Seoul (−3.2%, not
significant), whereas they were harmful in Washington.

**RQ2 is reinforced.** No test hour exceeds the training maximum, and the level bias disappears: +0.3%
overall, and between −0.3% and +1.0% in every month. This holds even though the test months were never seen
in training. In the Washington growth year, the bias was −11.9%.

## Data and split

- **Data:** `data/raw/SeoulBikeData.csv`, 8,760 hours from 01/12/2017 to 30/11/2018.
- **Closed hours:** the 295 hours with the system closed are treated as missing hours. They are neither
  targets nor lags.
- **Eligible hours:** 7,807, meaning hours with the system open in them and in the five lags.
- **Training and walk-forward validation:** 08/12/2017 to 14/09/2018 (6,600 h). This uses 10 folds × 10 runs
  and paired comparisons with n = 100.
- **Final test:** 15/09 to 30/11/2018 without the held-out week (1,039 h).
- **Held-out week:** 19 to 25/11/2018 (168 h). It was run once, at the end.

## Inputs (full scenario B, 52)

- hour (one-hot, 24) and day of week (one-hot, 7);
- holiday and working day (2);
- season (one-hot, 4) and month (sine and cosine, 2);
- continuous weather: temperature, humidity, wind, dew point and solar radiation (5);
- precipitation and visibility: rainfall, snowfall and visibility (3);
- lagged demand: t−1, t−2, t−3, t−24 and t−168 h (5).

Scenario A is B without the five lags.

## Network

- **Architecture:** MLP in NumPy, one hidden layer of 14 sigmoid units, sigmoid output.
- **Target:** min-max scaled to [0.1, 0.9] on training.
- **Training:** backpropagation with momentum 0.90, rate 0.10, batch 16, 500 epochs, fixed seeds.
- **Origin of the code:** `03_train_network.py`, `mlp.py`, `params.py`, `elman.py`, `closed_form.py` and
  `src/` are copied unchanged from the Washington study. Only the MLP is used here; the other modules are
  imported by the training script. Every setting is read from a `params_*.txt` file.

## Reproducing

```
pip install -r requirements.txt
python 02_prepare_seoul.py --scenario A
python 02_prepare_seoul.py --scenario B
python 03_train_network.py --params params_s01_A.txt      # about 1 h per configuration
python 03_train_network.py --params params_s01_B.txt
python 03_train_network.py --params params_s02_no_hour.txt  # ... one per params_s02_*.txt
python compare_seoul.py s01_B s01_A
python compare_seoul.py s01_B s02_no_demand s02_no_recent_demand s02_no_lagged_demand s02_no_hour \
    s02_no_weekday s02_no_day_type s02_no_annual_seasonality s02_no_weather s02_no_precipitation
python compare_with_washington.py
```

`04_held_out_week.py` produced `results_held_out_week_s01_B/` once. It refuses to run again while that
folder exists.

## Contents

| Path | What it is |
|---|---|
| `02_prepare_seoul.py` | builds `data_seoul_A/` and `data_seoul_B/` from the raw CSV |
| `03_train_network.py` | walk-forward training and final models (unchanged Washington code) |
| `04_held_out_week.py` | one-time forecast of the held-out week |
| `compare_seoul.py` | paired comparisons, Holm correction, classes |
| `compare_with_washington.py` | Seoul against Washington on the same measures |
| `params_s01_*.txt`, `params_s02_*.txt` | the 11 configurations |
| `results_*/` | `runs.csv` (100 runs per configuration) and `test_predictions.csv` |
| `results_held_out_week_s01_B/` | report and predictions of the held-out week |
| `docs/` | decision log, comparison with Washington, software environment |

The per-fold validation predictions and error curves (about 16 MB) are not in the repository. They are
regenerated by `03_train_network.py` with the same seeds.

## Data source

Seoul Bike Sharing Demand, UCI Machine Learning Repository, https://doi.org/10.24432/C5F62R, licensed CC BY 4.0.

## Citation

Aguiar, P., & Guingo, B. C. (2026). *Input Design versus Model Complexity in Hourly Bike-Sharing
Forecasting: Evidence from Washington and Seoul*. Manuscript submitted for publication.

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The dataset in `data/raw/` is
redistributed from the UCI Machine Learning Repository under its own license, CC BY 4.0.
