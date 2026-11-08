# Year-by-year backtest, 2010-2023 (does the result hold across years?)

Run Nov 7, 2026. Code: [`scripts/rolling_backtest_submit.py`](../scripts/rolling_backtest_submit.py) (Spark ML,
spark-submit) and [`scripts/summarize_rolling_backtest.py`](../scripts/summarize_rolling_backtest.py).
Outputs: [`rolling_backtest/`](../rolling_backtest/). Chart: [`figures/04_rolling_backtest_wape_by_year.png`](../figures/04_rolling_backtest_wape_by_year.png).

## Question

The main results (03e) rest mostly on 2025, a year we looked at many times. Does Random Forest beat the simple
baselines across many years, or was 2025 unusual?

## Method

Same UPS + FedEx LAX rows (`data/lax_rows.parquet`), same clues, same 5 models and setting grids as 03e, same 3
baselines. For each evaluation year Y from 2010 to 2023, only earlier data is used:

| Step (example: evaluating 2010) | Rows used |
|---|---|
| Fit every candidate setting | label months Oct 2003 - Dec 2008 (1,871 rows) |
| Choose each model's setting (lowest WAPE) | 2009 (290 rows) |
| Refit the chosen settings | Oct 2003 - Dec 2009 (2,161 rows) |
| Score one-month-ahead forecasts | 2010 (288 rows) |

Then everything moves forward one year. 14 years, 4,280 evaluated route-months in total.

- **Learned preprocessing follows the same boundaries.** The "top airports / aircraft, rest = Other" lists, the
  prediction cap (2x the biggest training month) and the zero-variance clue list are rebuilt from the tuning rows,
  then again from the refit rows. The 2003-2023 lists stored in the parquet are not used.
- The script checks the boundaries every year (tuning rows end before the validation year; refit rows end before the
  evaluation year). All 14 passed. Every model is scored on the same rows each year.
- Each row's clues come from its feature month and earlier (notebook 02), so a 2010 row holds nothing from later years.
- RF and GBT: 3 seeds (42, 1, 2), each scored separately, then averaged (same rule as 03e).
- Ran on Spark 3.5.6 (`local[2]`, same Spark version as the lab cluster), 24.8 minutes for 2011-2023 plus 2.4 for 2010.

**Code check first.** Run with 03e's original protocol (train to 2023, 03e's settings, lists and cap), the script
reproduced 03e: Decision Tree 0.1288 / 0.1288, Linear Regression 0.1416 / 0.1020, last month 0.1128 / 0.1059 (2025 /
2026 H1), and matched the lab-cluster run for RF (0.1035 / 0.0823) and GBT (0.1440 / 0.1303). GLR differed slightly
(0.1812 vs 0.1782 in 2025).

**Differences from 03e** (so these years aren't directly comparable to the 2025 number):
1. Each year's final model is refit **with** the validation year included (03e did not refit with 2024).
2. Category lists come from each fold's LAX training rows (03e used lists picked by national training weight).
3. The cap comes from each fold's LAX training rows (03e: national). It never mattered: the largest prediction was
   below the cap in every year.
4. On Spark 3.5.6 the Tweedie version of GLR runs (it failed on Databricks), and it was chosen in 12 of 14 years.

## Results: WAPE by year, UPS + FedEx LAX (lower is better; bold = lowest of the 8)

| Year | rows | RF | LR | GLR | DT | GBT | last month | 12-mo avg | same month LY |
|---|---|---|---|---|---|---|---|---|---|
| 2010 | 288 | 0.0797 | **0.0793** | 0.1133 | 0.0882 | 0.0856 | 0.0989 | 0.0849 | 0.1223 |
| 2011 | 279 | 0.0806 | 0.0703 | **0.0701** | 0.0913 | 0.0799 | 0.1092 | 0.0726 | 0.0766 |
| 2012 | 287 | 0.0761 | 0.0765 | 0.0866 | 0.0903 | 0.0808 | 0.1165 | 0.0783 | **0.0707** |
| 2013 | 270 | 0.0700 | **0.0651** | 0.0955 | 0.0861 | 0.0734 | 0.0984 | 0.0733 | 0.1044 |
| 2014 | 309 | 0.0775 | 0.0763 | 0.0930 | 0.0860 | **0.0750** | 0.1063 | 0.0785 | 0.0881 |
| 2015 | 289 | 0.0795 | **0.0693** | 0.1161 | 0.0941 | 0.0847 | 0.1082 | 0.0782 | 0.0757 |
| 2016 | 304 | **0.0896** | 0.0899 | 0.1166 | 0.1017 | 0.0912 | 0.1274 | 0.0938 | 0.0981 |
| 2017 | 312 | 0.0971 | **0.0952** | 0.1239 | 0.1083 | 0.1004 | 0.1403 | 0.1111 | 0.1014 |
| 2018 | 338 | 0.0959 | **0.0869** | 0.0996 | 0.1037 | 0.1053 | 0.1295 | 0.1015 | 0.1136 |
| 2019 | 304 | 0.1032 | **0.1020** | 0.1455 | 0.1094 | 0.1103 | 0.1420 | 0.1161 | 0.1302 |
| 2020 | 320 | **0.1117** | 0.1139 | 0.1193 | 0.1199 | 0.1249 | 0.1307 | 0.1301 | 0.1699 |
| 2021 | 354 | **0.1040** | 0.1179 | 0.1293 | 0.1102 | 0.1144 | 0.1289 | 0.1133 | 0.1891 |
| 2022 | 336 | **0.0901** | 0.0979 | 0.1465 | 0.1078 | 0.1138 | 0.1124 | 0.1135 | 0.1723 |
| 2023 | 290 | **0.1055** | 0.1178 | 0.1607 | 0.1130 | 0.1233 | 0.1202 | 0.1434 | 0.2052 |

## Pooled over all 14 years (4,280 route-months)

| Model | WAPE | vs last month | RMSE (k lbs) | UPS WAPE (vs LM) | FedEx WAPE (vs LM) |
|---|---|---|---|---|---|
| Linear Regression | **0.0894** | +25.2% | **458.5** | 0.1061 (+26.5%) | **0.0876** (+25.0%) |
| Random Forest | 0.0898 | +24.8% | 493.2 | **0.1033** (+28.4%) | 0.0884 (+24.3%) |
| Gradient-Boosted Trees | 0.0968 | +18.9% | 501.1 | 0.1189 (+17.6%) | 0.0945 (+19.1%) |
| 12-month average | 0.0984 | +17.6% | 528.8 | 0.1110 (+23.1%) | 0.0971 (+16.9%) |
| Decision Tree | 0.1005 | +15.8% | 529.7 | 0.1247 (+13.6%) | 0.0979 (+16.1%) |
| GLR | 0.1145 | +4.1% | 673.0 | 0.1221 (+15.4%) | 0.1137 (+2.6%) |
| same as last month | 0.1194 | - | 610.5 | 0.1443 | 0.1168 |
| same month last year | 0.1208 | -1.1% | 645.6 | 0.1198 (+17.0%) | 0.1208 (-3.5%) |

## How many years each model beat each baseline (WAPE, UPS + FedEx LAX, out of 14)

| Model | beats last month | (all 3 seeds) | beats 12-mo avg | beats same month LY | lowest of all 8 | median yearly gain vs last month |
|---|---|---|---|---|---|---|
| Random Forest | **14** | **14** | 12 | 11 | 5 | +26.4% |
| Linear Regression | **14** | n/a | **13** | **13** | **6** | +28.8% |
| Decision Tree | **14** | n/a | 6 | 9 | 0 | +15.4% |
| Gradient-Boosted Trees | 12 | 12 | 6 | 11 | 1 | +22.0% |
| GLR | 8 | n/a | 3 | 8 | 1 | +5.7% |

By carrier (out of 14): RF beat last month 14/14 for UPS and 14/14 for FedEx; LR 14/14 UPS, 13/14 FedEx.
Full per-carrier tables: [`rolling_backtest/wins.csv`](../rolling_backtest/wins.csv).

## What it shows

1. **Random Forest beat "same as last month" in all 14 years, with all 3 seeds**, by WAPE and by RMSE. Its yearly gain
   ranged from +12.3% (2023) to +34.7% (2012), median +26.4%. So RF beating "last month" was not a 2025 one-off.
2. **RF was not uniquely the best model.** Linear Regression tied it overall (pooled WAPE 0.0894 vs 0.0898), had lower
   pooled RMSE (458.5k vs 493.2k), and was lowest in 6 years vs RF's 5. LR and Decision Tree also beat "last month" in
   every year.
3. **RF's lead over the other models is recent.** RF was lowest in 2016 and every year 2020-2023, and beat LR in all
   four of 2020-2023 (average WAPE RF 0.103 vs LR 0.112). In 2010-2015 LR was ahead (0.073 vs RF 0.077).
4. **RF's gain over "last month" has shrunk over time:** about +19% to +35% per year in 2010-2019, +12% to +20% in
   2020-2023, and about +8% in the 03e 2025 result (different protocol, so compare with care).
5. **The 12-month average is a strong baseline** (pooled +17.6% vs last month; better than "last month" in 12 of 14
   years, the exceptions being 2022 and 2023). RF beat it in 12 of 14 years.
6. **What this changes about the 2025 story:** in 2025, only RF beat "last month", and Linear Regression did much worse
   (-25.5%). Over 2010-2023 that pattern was not typical: RF, LR and DT beat "last month" every year. The 2025 pattern
   looks more like 2020-2023, when RF led and LR fell back. Why LR got worse in recent years is not established.

## Wording for the paper and slides

- OK: "In a year-by-year backtest over 2010-2023, Random Forest had lower WAPE than 'same as last month' in all 14
  years. Linear Regression performed about as well overall; RF led in 2016 and 2020-2023."
- OK: "RF's advantage over 'last month' was smaller in recent years than in 2010-2019."
- Not OK: "RF is the best model across all years." (LR tied it pooled and won more individual years.)
- Not OK: "This proves the model works in practice." It is still an **exploratory backtest**: the method was designed
  after seeing the 2024-2025 results, and it assumes last month's numbers were available in time (BTS publishes later).
- Years are not independent tests (neighboring years share training data), so "14 of 14" is not a significance test.
- 270-354 route-months per year; per-carrier counts are smaller.
