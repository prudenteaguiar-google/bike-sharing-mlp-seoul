# Washington × Seoul: do the conclusions hold?

The network is the same as in Washington: an MLP with 14 hidden units, sigmoid, rate 0.10, momentum 0.90,
batch 16 and 500 epochs. The protocol is also the same:
- walk-forward with 10 folds × 10 runs;
- paired comparisons;
- Holm correction;
- classes fixed before running.

Nothing was re-tuned for Seoul. Seoul figures come from `compare_seoul.py` and `compare_with_washington.py`.
Washington figures come from the input ablation and the final-test predictions of the Washington study.

## RQ1: input formulation is what matters

Δ% is the change in validation RMSE when the group is removed (positive means the group helps).

| Group removed | Washington standard | Washington Xin | Seoul |
|---|---|---|---|
| All past demand | +66.0% important | +52.2% important | **+95.4% important** |
| Recent demand (t−1..t−3) | +60.0% important | +53.7% important | **+98.4% important** |
| Hour of day | +28.3% important | +28.5% important | **+40.9% important** |
| Day type | +2.9% important | +1.6% dispensable | +5.4% dispensable (Holm 0.055) |
| Day of week | +5.5% important | +2.3% dispensable | +3.5% dispensable |
| Seasonal lags (t−24, t−168) | +4.6% important | +1.3% dispensable | −3.9% dispensable (Holm 0.055) |
| Categorical weather¹ | +6.9% important | +7.2% important | +0.8% dispensable |
| Continuous weather | −0.6% dispensable | −2.6% harmful | −2.3% dispensable |
| Annual seasonality (month, season) | −5.0% harmful | −5.5% harmful | −3.2% dispensable |
| Year | +7.7% important | — | — (one year only) |

¹ Washington: weather situation (`weathersit`, 4 categories). Seoul: rainfall, snowfall and visibility, continuous.

**What holds**
- The order of importance is the same: recent demand first, then the hour of day, then the rest.
- Recent demand carries the whole gain of the lags. In Seoul the gain is even larger: without it the
  error almost doubles.
- Removing month and season never hurts the network.

**What does not hold**
- Month and season are **harmful** in Washington and only **dispensable** in Seoul. This fits the article's
  explanation. Washington has two years of a growing system, and the network uses the month to memorize the
  2011 level. Seoul has a single year, with no earlier level to memorize.
- The small-effect groups (day type, day of week, seasonal lags, weather) change class between the systems.
  In every case they sit close to the decision threshold.

**Final configuration**
- Washington removed month and season (47-14-1).
- Seoul kept full B (52-14-1), because no group was harmful.

## RQ2 / H3: the bias comes from level extrapolation

Bias is the mean of (forecast − observed). Bands are fractions of the training maximum.

| | Washington Xin (2012 test) | Washington standard (test) | Seoul (test) |
|---|---|---|---|
| Hours above the training maximum | 467 (5.5%) | 0 | 0 |
| Overall bias | −28.3 (−11.9%) | −5.9 (−2.5%) | **+2.8 (+0.3%)** |
| Bias by month | −8% to −16%, all negative | −3.5% to +0.2% | **−0.3% to +1.0%** |
| Bias in the 0.75–1.00 band of the maximum | −17.5% | −8.5% | −4.2% (3 h only) |
| Share of squared error above the training maximum | 52.9% | — | — |
| RMSE / observed mean | 0.279 | 0.164 | **0.112** |
| R² | 0.901 | 0.967 | 0.970 |

**H3 confirmed**
- Seoul's final test does not require extrapolating the level: its maximum is 3,277, against 3,556 in
  training.
- The bias disappears in every month and band.
- This happens even though September to November were **never seen in training**, because the data start in
  December 2017.
- So the network does not need to have seen the month; it needs to have seen the level. This supports the
  RQ2 reading in Washington: the remaining 2012 error comes from growth beyond the training range, not from
  the season or the architecture.

## Held-out week (run once)

| | Washington (10–16/12/2012) | Seoul (19–25/11/2018) |
|---|---|---|
| Network: RMSE / MAE / R² | 30.84 / 21.63 / 0.969 | 70.18 / 54.46 / 0.971 |
| RMSE / observed mean | 0.144 | 0.113 |
| Bias | −7.8 | −5.1 |
| Mean by hour × working day (RMSE) | 55.40 | 240.67 |
| Same hour yesterday (RMSE) | 102.97 | 303.07 |
| U vs mean / U vs yesterday | 0.557 / 0.300 | 0.292 / 0.232 |
| Hours with error ≤ 20% | 80.7% | 82.7% |

In Seoul, RMSE is 166.44 in validation, 99.59 on the test and 70.18 in the week. Relative to each period's
observed mean, these are 0.169 (mean 987), 0.112 (892) and 0.113 (621).

Validation is worse in relative terms for two reasons:
- The early folds train on few months (fold 1 has 2,640 h).
- Those folds validate on spring and summer, which training has not yet seen.

The test and the week use models trained on the whole preceding period. The week is not worse than the
test, so there is no sign of overfitting to validation.
