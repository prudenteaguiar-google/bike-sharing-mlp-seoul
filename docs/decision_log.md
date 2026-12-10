# Decision log — replication on the Seoul data

The study's own log. Rule: **append only at the end, never delete or rewrite**. Every design is recorded
here before it is run. This is the English version of the original log; file, folder, column and group
names refer to this repository.

---

## Entry of 30/11/2026 — study design (recorded before any training)

**Question:** do the RQ1 conclusions obtained in Washington hold on a second system, with nothing re-tuned?
There are three: recent demand matters most, month and season hurt, and the small MLP is enough. And does the
RQ2 behaviour change when the test does not require extrapolating the level?

**Decisions of the student (30/11/2026):** a separate study that reuses Washington's network code unchanged;
replicate without re-tuning hyperparameters; hours with the system closed are treated as missing hours.

**Data:** Seoul Bike Sharing Demand (UCI), `data/raw/SeoulBikeData.csv`, unchanged. 8,760 hours from
01/12/2017 to 30/11/2018, with no gaps and no missing values. Target: `Rented Bike Count` (mean 705, maximum
3,556). There are 295 hours with `Functioning Day = No`, all with zero count, concentrated in 13 days, 11 of
them between September and November 2018. The data cover **one year only**: they do not have a longer history
than Washington, contrary to what the future-work sentence of the Washington article says.

**Eligible hours:** an hour is a target if the system was open in it and in its five lags (t−1, t−2, t−3,
t−24, t−168, by the clock). That leaves 7,807 hours, the first on 08/12/2017; the 295 closed hours and another
658 without complete lags are excluded. Closed hours are neither targets nor lags, like the missing hours in
Washington.

**Split (analogous to the standard protocol, 85% / 15%):**
- training and walk-forward validation: 08/12/2017 to 14/09/2018, 6,600 hours;
- final test: 15/09 to 30/11/2018 without the held-out week, 1,039 hours;
- held-out week: 19 to 25/11/2018 (Monday to Sunday), 168 hours, run only once, at the end, with the closed
  configuration.

Walk-forward as in Washington: 10 folds × 10 runs. Fold 1 trains on the first 40% of the 6,600 hours, and the
remaining 60% is split into 10 validation blocks. Normalization is refitted in each fold, on training only.

**Inputs (full scenario B, 52):**
- hour: one-hot, 24;
- day of week: one-hot, 7, computed from the date;
- day type: holiday and working day (working day = Monday to Friday without holiday), binary, 2;
- season: one-hot, 4;
- month: sine and cosine, 2;
- continuous weather: temperature, humidity, wind, dew point, solar radiation; z-score, 5;
- precipitation and visibility: rainfall, snowfall, visibility; z-score, 3. They play the role of Washington's
  "weather situation", which Seoul does not have;
- lags t−1, t−2, t−3, t−24, t−168; z-score, 5.

There is no year flag (the period has one year only). Scenario A is B without the five lags (47 inputs).

**Network, transferred without tuning:** Washington's final configuration, with 14 hidden units, sigmoid,
min-max target [0.1, 0.9] on training, rate 0.10, momentum 0.90, batch 16 and 500 epochs. Seeds follow the
same scheme by fold and run.

**Experiments:**
- **s01, value of past demand:** A (47-14-1) against full B (52-14-1).
- **s02, ablation by group:** full B without one group at a time. Nine groups: all past demand, recent
  demand, seasonal lags (t−24, t−168), hour, day of week, day type, annual seasonality (month and season),
  continuous weather, precipitation and visibility.

That is 11 configurations, with B shared between s01 and s02: about 1,100 validation trainings plus 10 final
networks per configuration. The naive predictors (same hour yesterday; mean by hour and working day, on
training only) are evaluated on the same hours.

**Decision rules (Washington's, fixed now):**
- paired comparison (n = 100), a tie if |Δ| < 0.5 or p > 0.05;
- in the ablation, p corrected by Holm across the 9 groups;
- a group is important if Δ > 0.5 and Holm p < 0.05, harmful if Δ < −0.5 and Holm p < 0.05, and dispensable
  otherwise.

**Final Seoul configuration:** full B without the groups classified as harmful. If none is harmful, full B
stays. If more than one is, they are removed together, and that set is validated before the final test. Only
then the held-out week runs, once.

**Hypotheses recorded before running:**
- **H1:** the lags greatly reduce the validation error (in Washington, −37%).
- **H2:** removing month and season does not hurt the network. With a single year, the validation months of
  each fold never appeared in training, so the effect may be larger than Washington's −5%.
- **H3 (RQ2):** the maximum of the final test (3,277) is below the training maximum (3,556), so no error
  concentrated above the ceiling is expected. If the level bias appears anyway, it does not come from level
  extrapolation.

**Writing:** everything stays in the Seoul study, with scripts, derived data, parameters, results and this
log. Nothing of Washington is changed.

---

## Entry of 30/11/2026 — data preparation

The student confirmed: the network runs unchanged. `03_train_network.py` and `mlp.py` were not touched; only
the data folder (`data` parameter) and the output folder (`output`) change.

**Script:** `02_prepare_seoul.py`. It writes `data_seoul_A/` (47 inputs) and `data_seoul_B/` (52 inputs) in
the same format as Washington. Columns with the same meaning have the same names (hour_*, weekday_*, holiday,
working_day, month_sin, month_cos, season_*, cnt_lag_*), so the ablation groups work through the `remove`
parameter. Seoul's two weather groups are removed by column name
(temp,humidity,wind,dew_point,solar_radiation; rainfall,snowfall,visibility).

**Counts, matching the design:** 7,807 eligible hours (295 closed and 658 without complete lags excluded);
training of 6,600 h (08/12/2017 to 14/09/2018); final test of 1,039 h; held-out week of 168 h. Target in
training between 2 and 3,556, with a sigmoid ceiling of 4,000; no hour of the test or of the week exceeds the
ceiling (maxima 3,277 and 1,904).

**Compatibility test:** the network ran on the Seoul data with 2 folds, 1 run and 1 or 2 epochs, only to
check the reading and the `remove` of the 4 kinds of group. The output went to a temporary folder and is not a
result.

---

## Entry of 30/11/2026 — result of s01 (A against full B)

Run as recorded: `params_s01_A.txt` and `params_s01_B.txt`, network unchanged, 10 folds × 10 runs. Comparison
with `compare_seoul.py` (the same paired functions as the Washington ablation).

**Walk-forward validation (n = 100 pairs):**
- full B (52-14-1): RMSE 166.44 ± 42.58, MAE 112.52, R² 0.935;
- A without lags (47-14-1): RMSE 325.17 ± 82.32, MAE 236.78, R² 0.751;
- Δ (A − B) = +158.73, 95% CI [+143.35; +174.11], p < 0.0001; A worse in all 10 folds.

**H1 confirmed, with a larger effect than in Washington:** the lags reduce the validation RMSE by 48.8% (from
325.17 to 166.44); in Washington the reduction was 37%.

**Final test (1,039 h, record only, not used for choosing):** B RMSE 99.59, MAE 67.98, R² 0.970, bias +2.8
(individual networks 107.79 ± 7.45); A RMSE 211.21, MAE 141.57. Naive predictors on the same hours: mean by
hour and working day 393.94; same hour yesterday 427.18.

**Notes:**
- The validation error (166) is much larger than the final-test error (100). The validation folds cover
  spring and summer 2018, with high demand; the final test covers autumn, with a level already seen in
  training and a maximum below the ceiling (H3).
- Fold 10 has a high spread across runs (std 63 in B and 124 in A), a sign of a few bad runs in that block.
  Recorded; it does not change the decision.

**Next step:** s02, ablation of the 9 groups over full B, as recorded in the design.

---

## Entry of 30/11/2026 — result of s02 (ablation of the 9 groups)

Run as recorded: 9 files `params_s02_no_<group>.txt`, copies of s01_B that change only the output and
`remove`. Network unchanged, same seeds. Paired comparison against full B (validation RMSE 166.44), with Holm
across the 9 groups (`compare_seoul.py`).

| Without the group | Val. RMSE | Δ | 95% CI | Δ% | p | Holm p | folds worse | class |
|---|---|---|---|---|---|---|---|---|
| demand (5 lags) | 325.17 | +158.73 | [+143.35; +174.11] | +95.4% | <0.0001 | <0.0001 | 10/10 | important |
| recent demand (t−1..t−3) | 330.18 | +163.74 | [+148.73; +178.76] | +98.4% | <0.0001 | <0.0001 | 10/10 | important |
| seasonal lags (t−24, t−168) | 159.92 | −6.52 | [−11.44; −1.59] | −3.9% | 0.0095 | 0.0549 | 1/10 | dispensable |
| hour | 234.55 | +68.11 | [+59.39; +76.84] | +40.9% | <0.0001 | <0.0001 | 10/10 | important |
| day of week | 172.31 | +5.87 | [−1.27; +13.00] | +3.5% | 0.1070 | 0.2415 | 7/10 | dispensable |
| day type | 175.38 | +8.94 | [+2.22; +15.66] | +5.4% | 0.0092 | 0.0549 | 10/10 | dispensable |
| annual seasonality (month, season) | 161.11 | −5.33 | [−10.89; +0.23] | −3.2% | 0.0604 | 0.2415 | 5/10 | dispensable |
| continuous weather | 162.68 | −3.75 | [−7.75; +0.24] | −2.3% | 0.0654 | 0.2415 | 2/10 | dispensable |
| precipitation and visibility | 167.81 | +1.37 | [−5.63; +8.38] | +0.8% | 0.7005 | 0.7005 | 4/10 | dispensable |

Check: "without demand" reproduces scenario A of s01 exactly (325.17), as it should (same columns and seeds).

**Classification:** three important groups (recent demand, all demand, hour); none harmful; the other six
dispensable.

**Reading:**
- Recent demand concentrates the whole gain of the lags, as in Washington. The seasonal lags (t−24, t−168)
  even improved the network when removed (raw p 0.0095, 9 of 10 folds better), but do not pass the Holm
  correction (0.0549). By the recorded rule, they are dispensable.
- Day type worsens 10/10 folds when removed (+5.4%), but also stays at 0.0549 after Holm.
- **H2 confirmed:** removing month and season does not hurt (−3.2%, Holm 0.24). The improvement is smaller
  than predicted and not significant; in Washington the group was harmful (−5%).
- With the recent lags, continuous weather adds nothing measurable in validation.

**Final Seoul configuration, by the rule recorded before running:** no group is harmful, so **full B (52-14-1,
s01_B)** stays. There is no set of removals to validate.

**Next step:** run the held-out week (19 to 25/11/2018) once, with the full B configuration, in a script of
its own (Washington's `04_final_validation.py` is not touched).

---

## Entry of 30/11/2026 — design of the held-out week (recorded before running)

**Script:** `04_held_out_week.py`, an adapted copy of Washington's `04_final_validation.py` (which is not
touched or run). The logic is the same; only the output folder (`results_held_out_week_<exp>/`) and two
guards change: it refuses data without `protocol seoul` in `scale.txt` and refuses to run again if the
folder already exists.

**Configuration:** full B, `params_s01_B.txt` (52-14-1, rate 0.10, momentum 0.90, batch 16, 500 epochs,
nothing removed), closed by the s02 rule.

**Simulation:** the network "goes into production" on Monday 19/11/2018. The 10 models train on the 7,519
eligible hours before the week (6,600 of training and 919 of the final test up to 18/11), with the
normalization recomputed on those hours, and forecast the 168 hours from 19 to 25/11. The 120 final-test hours
after the week (26 to 30/11) are not used. Seeds: seed + 800,000 + run, as in Washington. Forecast = mean of
the 10 models, one hour ahead with the actual rentals of the previous hours.

**Report:** RMSE, MAE and R² of the network and of the two naive predictors (mean by hour and working day,
same hour yesterday), U, bias, individual networks, hits within 20% in the hours with at least 20 rentals, and
a summary by day.

**Runs once only.** The result is recorded here, whatever it is, and nothing is re-tuned afterwards.

---

## Entry of 01/12/2026 — result of the held-out week (run once)

Run as recorded: `python 04_held_out_week.py --params params_s01_B.txt`, one single time. 10 full-B models
(52-14-1) trained on the 7,519 hours before 19/11/2018. Output in `results_held_out_week_s01_B/`.

| Predictor | RMSE | MAE | R² |
|---|---|---|---|
| network (mean of the 10) | 70.18 | 54.46 | 0.971 |
| mean by hour × working day | 240.67 | 168.98 | 0.658 |
| same hour yesterday | 303.07 | 185.70 | 0.457 |

Individual networks: 81.38 ± 7.16 (from 71.97 to 98.04). Bias −5.07. U = 0.292 against the mean and 0.232
against yesterday. Hours with error ≤ 20%: 139 of 168 (82.7%). Daily totals between −1.9% and +2.6% from
Monday to Saturday, and −7.3% on Sunday. Daily peaks followed closely (for example, Monday: actual 1,904,
forecast 1,843).

Relative to the observed mean: week 0.113, final test 0.112, validation 0.169. The week is not worse than the
final test, so there is no sign of overfitting to validation.

---

## Entry of 01/12/2026 — comparison with Washington

Script `compare_with_washington.py` (reads only written results) and document
`docs/comparison_washington_seoul.md`.

**RQ1, holds:**
- The order of what matters is the same: recent demand (Seoul +98%, Washington +60% / +54%), then the hour of
  day (+41%, against +28%).
- Removing month and season never hurts.

**RQ1, does not hold:**
- Month and season are harmful in Washington and only dispensable in Seoul. This fits the article's
  explanation: in Washington the network memorizes the 2011 level through the month, and Seoul has a single
  year, with no earlier level to memorize.
- The small-effect groups change class between the systems.

**H3 confirmed:**
- Seoul's final test has no hour above the training maximum.
- The bias is +2.8 (+0.3%) overall and stays between −0.3% and +1.0% in every month. In Washington (Xin) it
  is −28.3 (−11.9%), every month is negative, and 52.9% of the squared error lies above the training maximum.
- The bias vanishes in Seoul even though September to November were never seen in training. To avoid the
  error, the network needs to have seen the level, not the month. This reinforces the answer to RQ2.
- Seoul's relative error is lower: RMSE/mean of 0.112 on the final test, against 0.164 in standard Washington.

**Seoul study closed.** Pending for discussion with the student: taking it to GitHub in English, to the
article (TMLR revision), and correcting the sentence about Seoul's "longer history".

---

## Entry of 10/12/2026 — repository made public, MIT License

The Seoul study is now part of the main text of the article submitted to the Journal of Forecasting
("Input Design versus Model Complexity in Hourly Bike-Sharing Forecasting: Evidence from Washington and
Seoul", Prudente Aguiar and Bruno Clemente Guingo). The anonymity needed for TMLR ended with its desk
rejection, and the new journal's review is single-anonymized, so this repository and the Washington
repository (https://github.com/prudenteaguiar-google/bike-sharing-mlp) are made public before submission.
The code is released under the MIT License; the UCI dataset keeps its own license, CC BY 4.0. README updated
with the article, a link to the Washington repository, a citation and a License section. No result changed.

**Before going public (same day):** the git history was restarted from a single commit with the current
files, authored with the GitHub no-reply address, so that the personal e-mail of the earlier commit does not
remain public. No file content changed.
