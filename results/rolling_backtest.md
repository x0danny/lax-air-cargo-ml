# Year-by-year backtest, 2010-2023 (does the result hold across years?)

Run Nov 7, 2026 by Daniel on **Databricks Free Edition (Serverless)**, notebook
[`notebooks/10_rolling_backtest.py`](../notebooks/10_rolling_backtest.py). Run time: 3.3 min code check + 1 h 37 min for
the 14 years. Full printed output: [`rolling_backtest/databricks_run_output.txt`](../rolling_backtest/databricks_run_output.txt);
notebook with outputs: [`run_exports/10_rolling_backtest.html`](../run_exports/10_rolling_backtest.html).
Tables as CSV: [`rolling_backtest/`](../rolling_backtest/). Chart: [`figures/04_rolling_backtest_wape_by_year.png`](../figures/04_rolling_backtest_wape_by_year.png).

## Question

The main results (03e) rest mostly on 2025, a year we looked at many times. Does Random Forest beat the simple
baselines across many years, or only in 2025?

## Method

Same UPS + FedEx LAX rows (`t100_lax_rows`, 7,268 rows), same clues, same 5 models and setting grids as 03e, same 3
baselines. For each evaluation year Y from 2010 to 2023, only earlier data is used:

| Step (example: evaluating 2010) | Rows used |
|---|---|
| 1. Fit every candidate setting | label months Oct 2003 - Dec 2008 (1,871 rows) |
| 2. Choose each model's setting (lowest WAPE) | 2009 (290 rows) |
| 3. Refit the chosen settings | Oct 2003 - Dec 2009 (2,161 rows) |
| 4. Score one-month-ahead forecasts | 2010 (288 rows) |

Then everything moves forward one year: 14 years, 4,280 evaluated route-months.

- **Learned preprocessing follows the same boundaries.** The "top airports / aircraft, rest = Other" lists, the
  prediction cap (2x the biggest training month) and the no-variation clue list are rebuilt from the step-1 rows, then
  again from the step-3 rows. The 2003-2023 lists stored in `t100_lax_rows` are not used.
- Each row's clues come from its feature month and earlier (notebook 02), so a 2010 row holds nothing from later years.
- RF and GBT: 3 seeds (42, 1, 2), each scored separately, then averaged (same rule as 03e).

**Checks (all passed, see the run output):**
- **Code check:** re-running 03e's original setup matched 03e to 4 decimals for RF 0.1038 / 0.0832, Decision Tree
  0.1288 / 0.1288, GBT 0.1404 / 0.1251, Linear Regression 0.1416 / 0.1020 and all three baselines (last month 0.1128 /
  0.1059) (2025 / 2026 H1). **GLR did not match** (0.1773 vs 0.1807 in 2025, 0.1608 vs 0.1637 in 2026 H1). The GLR
  discrepancy remains unexplained. The RF-versus-baseline results are unaffected.
  ([`code_check_vs_03e.csv`](../rolling_backtest/code_check_vs_03e.csv))
- **Date boundaries checked every year** (tuning rows end before the validation year; refit rows end before the
  evaluation year): 14 of 14 passed.
- No blank predictions; every model scored on the same rows each year; "lowest of all 8" adds up to 14.

**Differences from 03e** (so the yearly numbers aren't directly comparable to the 2025 number):
1. Each year's final model is refit **with** the validation year included (03e did not refit with 2024).
2. Category lists and the cap come from each year's LAX training rows (03e used national-based ones).
3. Tweedie GLR fails on Databricks (as in 03e), so GLR only had Poisson and log-Gaussian; Poisson was chosen every year.

## WAPE by year, UPS + FedEx LAX (lower is better; bold = lowest of the 8)

| Year | RF | LR | GLR | DT | GBT | last month | 12-mo avg | same month LY |
|---|---|---|---|---|---|---|---|---|
| 2010 | 0.0811 | **0.0793** | 0.1149 | 0.0882 | 0.0850 | 0.0989 | 0.0849 | 0.1223 |
| 2011 | 0.0791 | **0.0703** | 0.0974 | 0.0913 | 0.0767 | 0.1092 | 0.0726 | 0.0766 |
| 2012 | 0.0770 | 0.0765 | 0.1078 | 0.0903 | 0.0780 | 0.1165 | 0.0783 | **0.0707** |
| 2013 | 0.0712 | **0.0651** | 0.1296 | 0.0861 | 0.0747 | 0.0984 | 0.0733 | 0.1044 |
| 2014 | 0.0775 | **0.0763** | 0.1182 | 0.0860 | 0.0767 | 0.1063 | 0.0785 | 0.0881 |
| 2015 | 0.0796 | **0.0693** | 0.1249 | 0.0941 | 0.0841 | 0.1082 | 0.0782 | 0.0757 |
| 2016 | 0.0907 | **0.0899** | 0.1235 | 0.1017 | 0.0915 | 0.1274 | 0.0938 | 0.0981 |
| 2017 | 0.0975 | **0.0952** | 0.1244 | 0.1083 | 0.1049 | 0.1403 | 0.1111 | 0.1014 |
| 2018 | 0.0973 | **0.0869** | 0.1246 | 0.1037 | 0.1065 | 0.1295 | 0.1015 | 0.1136 |
| 2019 | 0.1031 | **0.1020** | 0.1561 | 0.1094 | 0.1136 | 0.1420 | 0.1161 | 0.1302 |
| 2020 | **0.1106** | 0.1139 | 0.1442 | 0.1199 | 0.1250 | 0.1307 | 0.1301 | 0.1699 |
| 2021 | **0.1034** | 0.1179 | 0.1413 | 0.1102 | 0.1089 | 0.1289 | 0.1133 | 0.1891 |
| 2022 | **0.0885** | 0.0979 | 0.1395 | 0.1078 | 0.1154 | 0.1124 | 0.1135 | 0.1723 |
| 2023 | **0.1079** | 0.1178 | 0.1658 | 0.1130 | 0.1240 | 0.1202 | 0.1434 | 0.2052 |

Rows per year: 270-354.

## Pooled over all 14 years

| Method | Both: WAPE | vs last month | RMSE (k lbs) | UPS: WAPE (vs LM) | FedEx: WAPE (vs LM) |
|---|---|---|---|---|---|
| Linear Regression | **0.0894** | +25.2% | **458.5** | 0.1061 (+26.5%) | **0.0876** (+25.0%) |
| Random Forest | 0.0901 | +24.5% | 492.5 | **0.1038** (+28.1%) | 0.0887 (+24.1%) |
| Gradient-Boosted Trees | 0.0970 | +18.8% | 506.6 | 0.1180 (+18.2%) | 0.0947 (+18.9%) |
| 12-month average | 0.0984 | +17.6% | 528.8 | 0.1110 (+23.1%) | 0.0971 (+16.9%) |
| Decision Tree | 0.1005 | +15.8% | 529.7 | 0.1247 (+13.6%) | 0.0979 (+16.1%) |
| same as last month | 0.1194 | - | 610.5 | 0.1443 | 0.1168 |
| same month last year | 0.1208 | -1.1% | 645.6 | 0.1198 (+17.0%) | 0.1208 (-3.5%) |
| GLR (Poisson) | 0.1288 | -7.9% | 681.3 | 0.1391 (+3.6%) | 0.1277 (-9.4%) |

Rows: 4,280 both (UPS 858, FedEx 3,422). UPS RMSE: RF 186.9k vs LR 186.6k (a tie).

## How many years each method beat each baseline (WAPE, UPS + FedEx LAX, out of 14)

| Method | beats last month | (all 3 seeds) | beats 12-mo avg | beats same month LY | lowest of all 8 | median yearly gain vs last month |
|---|---|---|---|---|---|---|
| Linear Regression | **14** | n/a | **13** | **13** | **9** | +28.8% |
| Random Forest | **14** | **14** | 12 | 11 | 4 | +26.7% |
| Decision Tree | **14** | n/a | 6 | 9 | 0 | +15.4% |
| Gradient-Boosted Trees | 12 | 12 | 8 | 10 | 0 | +21.1% |
| 12-month average | 12 | n/a | - | 11 | 0 | +21.2% |
| same month last year | 8 | n/a | 3 | - | 1 | +10.3% |
| GLR (Poisson) | 5 | n/a | 0 | 5 | 0 | -10.1% |
| same as last month | - | - | 2 | 6 | 0 | - |

By carrier ([`wins_ups.csv`](../rolling_backtest/wins_ups.csv), [`wins_fedex.csv`](../rolling_backtest/wins_fedex.csv)):
RF beat last month 14/14 for UPS and 14/14 for FedEx; LR 14/14 UPS, 13/14 FedEx. For UPS, **"same month last year" was
the lowest of all 8 in 6 of 14 years** (LR 4, RF 2).

## What it shows

1. **Random Forest beat "same as last month" in all 14 years, with all 3 seeds.** Its yearly gain ranged from +10.2%
   (2023) to +33.9% (2012), median +26.7%. RF's advantage over that baseline was not confined to 2025.
2. **RF was not the best model overall.** Linear Regression had the lowest pooled WAPE (0.0894 vs 0.0901) and RMSE
   (458.5k vs 492.5k), and was the lowest of all 8 in 9 of 14 years vs RF's 4. LR and Decision Tree also beat "last month"
   every year.
3. **RF led only in the most recent years.** RF was lowest in 2020, 2021, 2022 and 2023 and beat LR in each of them
   (average WAPE 0.103 vs 0.112). In 2010-2015 LR was ahead (0.073 vs RF 0.078).
4. **RF's gain over "last month" was smaller in 2020-2023** (+10% to +21%) than in 2011-2019 (+25% to +34%). These years
   all use the same procedure, so that comparison is fair. Don't extend the trend to the 03e 2025 number (+8%): its
   training procedure differs.
5. **Simple baselines are strong.** The 12-month average beat "last month" in 12 of 14 years (not 2022, 2023). For UPS,
   "same month last year" was often the best of all 8, which fits 03e's permutation result (UPS leans on last year's same
   month).
6. **What this changes about the 2025 story:** in 2025 only RF beat "last month" and Linear Regression did much worse
   (-25.5%). Over 2010-2023 that was not typical: RF, LR and DT beat "last month" every year, and LR was usually the best.
   The 2025 pattern looks more like 2020-2023, when RF led and LR fell back, but the 2025 run used a different
   procedure (no refit with the validation year), so keep the two evaluations separate rather than calling 2025
   "unusual". Why LR got worse recently is not established.

## Wording for the paper and slides

- OK: "In a year-by-year backtest over 2010-2023, Random Forest had lower WAPE than 'same as last month' in all 14 years.
  Linear Regression performed as well or better overall (lowest in 9 of 14 years); RF was lowest in 2020-2023."
- OK: "RF's advantage over 'last month' was not confined to 2025."
- Not OK: "RF is the best model." / "Only RF beats the baseline." (True in 2025, not across 2010-2023.)
- Not OK: "2025 wasn't lucky" or "this proves the model works in practice." It is an **exploratory backtest**: the method
  was designed after seeing 2024-2025, it assumes last month's numbers were available in time, and neighboring years
  share training data, so "14 of 14" is a consistency count, not a significance test.
- Not OK: "the models never peeked ahead." The printed date boundaries show training always ended before the test year,
  but that doesn't independently prove every upstream feature and selection step is free of later information. One
  known example: the backtest uses today's revised BTS data, not the numbers published at the time, so it is a
  test in hindsight, not a replay of what could have been forecast back then.
- 270-354 route-months per year; per-carrier counts are smaller (UPS 858 total).
