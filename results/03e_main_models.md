# Main results: 5 models on UPS + FedEx at LAX (notebook 03e)

Run Oct 22, 2026 on Databricks Free Edition (Serverless, Spark 4.2.0, Python 3.12).
Code: [`notebooks/03e_lax_only_models.py`](../notebooks/03e_lax_only_models.py).

## Setup

| | |
|---|---|
| Training rows | **6,441** UPS + FedEx route-months touching LAX, label months Oct 2003 - Dec 2023 (UPS 1,323 / FedEx 5,118; 242 routes) |
| Settings picked on | 2024 (323 route-months), lowest WAPE |
| Test | 2025 (354 route-months: UPS 128 / FedEx 226). **Exploratory backtest**: we looked at it many times while building, so it is not untouched. |
| Later check | Jan - Jun 2026 (150 route-months) |
| Target | Next month's freight + mail, lbs, service classes G/P. Same number for actuals, models and baselines. |
| Seeds | Random Forest and GBT fit with seeds 42, 1, 2. **Each seed is scored on its own, then the 3 scores are averaged.** (Averaging the predictions first would be a different model, an ensemble.) |

**Data checks (all passed):** only 5X/FX rows, all touch LAX, no duplicate route-months, no blank values, no training
row after Dec 2023, 2025 "last month" WAPE = 0.1128 (matches notebook 03d).

## Settings each model won with (2024 WAPE)

| Model | Winning setting | 2024 WAPE |
|---|---|---|
| Linear Regression | regParam 0 | 0.1416 |
| Generalized Linear Regression | Poisson family, log link (Tweedie failed to run: "Failed to find a default value for link"; log-Gaussian 0.6196) | 0.1712 |
| Decision Tree | depth 8, min 10 rows per leaf | 0.1175 |
| Random Forest | depth 8, min 10 rows per leaf (depth 10 = 0.1067) | 0.1066 |
| Gradient-Boosted Trees | depth 6 | 0.1220 |

LR, DT, RF and GBT predict the **change** from last month (answer = last month + change). GLR predicts the weight itself.
Every prediction is kept between 0 and 2x the biggest month in national training (263,327,936 lbs).

## Results: WAPE (lower is better) and % less error than "same as last month"

| Model | 2025 both | 2025 UPS | 2025 FedEx | 2026 H1 both | 2026 H1 UPS | 2026 H1 FedEx |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.1038 (+8.0%)** | **0.1144 (+17.6%)** | **0.1005 (+3.9%)** | **0.0832 (+21.4%)** | 0.0879 (+21.9%) | **0.0817 (+21.2%)** |
| Decision Tree | 0.1288 (-14.2%) | 0.1589 | 0.1194 | 0.1288 | 0.1647 | 0.1170 |
| Gradient-Boosted Trees | 0.1404 (-24.4%) | 0.1743 | 0.1297 | 0.1251 | 0.1280 | 0.1241 |
| Linear Regression | 0.1416 (-25.5%) | 0.1665 | 0.1338 | 0.1020 (+3.7%) | 0.0911 | 0.1055 |
| GLR (Poisson) | 0.1807 (-60.1%) | 0.2772 | 0.1503 | 0.1637 | 0.2439 | 0.1373 |
| same as last month | 0.1128 | 0.1389 | 0.1046 | 0.1059 | 0.1125 | 0.1037 |
| 12-month average | 0.1537 | 0.1540 | 0.1536 | 0.0866 | **0.0854** | 0.0870 |
| same month last year | 0.2759 | 0.3010 | 0.2680 | 0.1169 | 0.1228 | 0.1150 |

**Across years:** a separate year-by-year backtest (2010-2023, `results/rolling_backtest.md`) found RF beat "last month" in all 14 years, but Linear Regression did as well or better overall (lowest in 9 of 14 years vs RF's 4). The "only RF beat last month" result below is specific to 2025.

**Plain reading**
- **Only Random Forest beat "same as last month" in 2025.** The other four did worse than the simple guess.
  We report all five anyway.
- RF helped UPS much more than FedEx in 2025 (about 18% vs 4%).
- In 2026 H1 the 12-month average came close to RF overall and **beat it on UPS** (0.0854 vs 0.0879).
- Why the other four lost in 2025 is **not established**. An earlier guess was that 6,441 rows is too few for them.
  The year-by-year backtest (`results/rolling_backtest.md`) weakens that: historical runs show that LR and DT could
  outperform "last month" with fewer training observations (2010 used 2,161 rows). Therefore, sample size alone is not
  an established explanation for their weaker 2025 performance; the cause remains unresolved. (Trained on the national
  data, four of the five did better on the same 2025 LAX rows; see the table at the end.)

## RF is best by WAPE, not by every measure (RMSE, from the cluster rerun)

RMSE punishes a few big misses more than WAPE does.

| Comparison | WAPE winner | RMSE winner |
|---|---|---|
| All LAX 2025 | RF 10.35% vs last month 11.28% | RF 320.1k vs 331.7k |
| UPS 2025 | RF 11.8% vs 13.9% | RF 240.4k vs 299.5k |
| FedEx 2025 | RF 9.89% vs 10.46% | **last month** 348.6k vs RF 357.5k |
| All LAX 2026 | RF 8.23% | **12-month avg** 281.9k vs RF 316.4k |
| UPS 2026 | **12-month avg** 8.54% vs RF 8.73% | **12-month avg** 194.0k vs RF 232.5k |

## What Random Forest leans on (permutation importance, 2025 rows)

Shuffle one clue at a time across the 2025 rows and see how much worse RF gets (seed 42, one shuffle each).
Unshuffled: WAPE 0.1018 both / UPS 0.1116 / FedEx 0.0987, RMSE 312.0k.

| Clue | WAPE goes up by | % of base error | UPS | FedEx |
|---|---|---|---|---|
| Month of year (which month we're predicting) | +0.0108 | 10.6% | +0.0132 | +0.0101 |
| Same month last year (`wt_lag12`) | +0.0108 | 10.6% | +0.0259 | +0.0060 |
| Running hot/cold vs 12-month average (`wt_vs_avg12`) | +0.0020 | 2.0% | +0.0124 | -0.0013 |
| Last month (`wt_lag1`) | +0.0019 | 1.8% | +0.0064 | +0.0005 |
| Origin airport | +0.0015 | 1.5% | | |

Everything else <= 0.0013 (noise level with 354 rows). **Reading:** shuffling the two seasonal clues (which month it is,
and what the route carried that month last year) hurt the 2025 forecast most. That suggests the LAX RF **relies heavily
on seasonal information**. It is a plausible explanation, not a full account of what the model learned (one shuffle per
clue, overlapping clues can hide each other, 354 rows). Shuffling "same month last year" hurt UPS about 4x more than FedEx. (Last month's weight is also the starting point the change is added to, and that copy is not
shuffled, which is why `wt_lag1` looks small.)

Built-in tree importance disagrees (`carrier_wt_lag1` ranks #3 there but ~0 in permutation). We report permutation as
the more trustworthy one: built-in importance favors clues the trees split on often, even if shuffling them doesn't hurt.

This permutation result is for the **LAX-trained RF** (03e Step 7). Appendix notebook 03c has a separate permutation
run on the **national** RF; don't use that one to explain the LAX model.

## Lab tools (rubric): CrossValidator and TrainValidationSplit (03e Step 6, LAX RF)

RF, min 10 rows per leaf. TVS = random 80/20; CV = 4 folds of whole year blocks (2003-08, 2009-13, 2014-18, 2019-23);
"ours" = train to 2023, score 2024. All three pick **depth 10** (RMSE 419.3k / 446.4k / 431.1k). Our WAPE tuning
picked 8; depth 8 vs 10 differ by 0.0001 WAPE. These are **demonstrations of Spark's tools**, not the forecast test:
both mix years, so they can train on later years to check earlier ones.

## Training time (6,441 rows, Databricks Serverless)

LR 13.8 s | GLR 15.5 s | DT 4.8 s | RF 5.9 s | GBT 47.7 s.

## Appendix: national training vs LAX-only, same 827 LAX route-months

Notebook 03 trained the same 5 models on **all U.S. routes** (the Oct 2003 - Dec 2023 part of the 1,160,994 prepared
route-month rows; that total covers all splits, not just training). Scored only on the UPS + FedEx LAX
rows (key check passed). Descriptive only: national settings were tuned on all routes with one seed.

| Model | 2025 national | 2025 LAX-only | 2026 H1 national | 2026 H1 LAX-only |
|---|---|---|---|---|
| RF | 0.1069 | 0.1038 | 0.0747 | 0.0832 |
| DT | 0.1077 | 0.1288 | 0.0824 | 0.1288 |
| GBT | 0.1150 | 0.1404 | 0.0767 | 0.1251 |
| LR | 0.1123 | 0.1416 | 0.0881 | 0.1020 |
| GLR | 0.1004 | 0.1807 | 0.0805 | 0.1637 |

National training helped 4 of 5 models a lot on the same LAX rows, and every model in 2026 H1. RF is roughly a tie in
2025. Small data seems to be enough for RF, but not for the other model types.
