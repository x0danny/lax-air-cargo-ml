# Wording rules for the paper and slides

These came out of several rounds of checking (including an outside audit). If a sentence in the paper or slides
breaks one of these, fix the sentence, not the rule.

## The headline

| Say | Don't say |
|---|---|
| "Random Forest had the **lowest WAPE** overall: about 8% less error than 'same as last month' in 2025, on both Databricks and the lab cluster." | "Random Forest was the best model." (It is not best by RMSE in FedEx 2025, all-LAX 2026 or UPS 2026.) |
| "UPS 2025: about 15-18% better than last month." (15.1% cluster, 17.6% Databricks) | One exact UPS number as if it were fixed. |
| "RF beat 'last month' in the aggregate comparisons." | "RF wins on every route / every month." |
| "WAPE 0.10 = the total miss was 10% of the total pounds." | "90% accurate." |
| "R2 of 0.94 is normal here: 'last month' alone gets ~0.94, because big routes stay big." | "R2 0.94 means the model is 94% accurate." |

## Evaluation language (added Nov 7 after outside review)

| Say | Don't say |
|---|---|
| "WAPE = total **absolute** forecast error / total actual pounds." | "total pounds missed" (sounds like over- and under-predictions cancel). |
| "A high R2 alone doesn't show improvement over an already-strong baseline; 'last month' also gets ~0.94." | "R2 is useless." |
| "2025 **exploratory backtest**" (use the same phrase everywhere). | "2025 test" with no qualifier. |
| Flat months: "**on average** across flat months, 'last month' had the smaller miss in 2025 and 2026." | "RF lost every flat month." |
| "RF did worse than 'last month' over 2024 as a whole, including every month Apr-Oct." | "RF lost all of 2024." |

## The data itself

| Say | Don't say |
|---|---|
| "**Monthly aggregated** records: one row per carrier, route, aircraft type and service class per month." | "data on every cargo flight leg" / "flight records". |
| Market table = "**on-flight market** information (where traffic was loaded and unloaded under one flight number)." | "where the cargo was really headed" / "final destination". |
| "1,160,994 prepared route-month rows across all splits." | "trained on 1.16M rows" (training is only the Oct 2003 - Dec 2023 part). |
| "Clues describe the month through month-end; we **assume** they were available when forecasting." | Implying those numbers were public at the time (BTS publishes months later). |

## Model behavior: measured vs explained

| Measured (OK to state) | Explanation (label as plausible / hypothesis) |
|---|---|
| RF predicted below the previous month in Apr-Oct 2024 and did worse than "last month" in those months. | "RF had never seen a mail stream like this." |
| January and December accounted for RF's net 2025 advantage on SDF. | "RF knows January drops." |
| In the LAX permutation test, shuffling the seasonal clues hurt most. | "RF is a peak-season model" / "RF learned seasonality" as a full account. |

Use the **LAX** permutation and CV/TVS results (03e Steps 6-7) to describe the LAX model. Appendix notebook 03c is the
**national** RF: if shown, label it "national model" and don't use it to explain the LAX RF.

## Reproduction (cluster vs Databricks)

| Say | Don't say |
|---|---|
| "The job ran successfully on YARN; the reported data checks matched; forecasting results were broadly similar." | "Same answers" / "identical" / "the exact match proves the pipeline is identical." |
| "DT and LR matched to 4 decimals, which is consistent with the same pipeline." | That match as proof. |
| "The causes of the GBT/GLR differences were not isolated." | "The differences are from Spark versions and randomness" as fact. |

## Verification claims

- Only cite checks whose code **and** output we can show. LAWA cross-check: code in notebook 01 cell G, output saved
  in `run_exports/01_cell_G_lawa_cross_check.txt` (Nov 9). OK: "cargo totals match LAWA within 1.7% for UPS and FedEx
  (2021, 2025)". Not OK: "our 22M rows match the airport" (only 2 years x 2 carriers), or a reason for the FedEx
  flight-count gap.
- Don't cite the outside raw-data rebuild from the Oct 18 notes unless its script and comparison output are found and
  added to the repo.

## What the forecast is

- Monthly forecasts only. **No claims about nightly, per-flight, per-shift or per-can load planning.**
- Say: "measures historical forecasting performance assuming timely access to last month's data; not a live
  forecasting service." (BTS publishes months late; a carrier wouldn't see competitors' numbers.)
- One-month-ahead forecasts made each month. Not 30 months predicted in advance.
- 2025 is a "chronological backtest we looked at across runs", not an "untouched test".
- Error reductions are **forecast error**, not freight or money saved.

## Seeds

- RF and GBT are scored **per seed, then the scores are averaged**. An average of the 3 seeds' predictions is a
  different model (an ensemble) and appears only as a picture in notebook 08.
- A seed range is not a significance test.

## UPS LAX -> SDF case study

| Say | Don't say |
|---|---|
| "Mail accounts for about three-quarters of the 2024-25 growth." | "The USPS contract caused the growth." |
| "Mail jumped the month UPS won the USPS contract (Apr 2024)." | "The USPS contract caused RF's 2024 misses." |
| "RF lagged the 2024 climb; one hypothesis is it had no history of a new mail stream on this route." | That hypothesis stated as fact. |
| "Fuller by weight" (~70% -> ~92%). | "Planes leave full" / anything about container positions or space. |
| "Majority of RF runs beat last month in X of Y months." (a count of wins) | Treating that count as the size of the improvement. |

SDF's error will differ from the all-LAX error because the routes differ. What must match is the scoring method.

## Ramp knowledge and coworkers

- Coworker checks are "**consistent in scale**". Monthly averages cannot confirm particular flights, shifts or can
  fullness.
- **Do not use "arrivals per weekday"** (it divided by an assumed 21.7 weekdays). Use **monthly arrivals**. Weekend
  operations can be mentioned as ramp context, not as a computed number.
- "Planning equivalents" (lbs / 2,000-3,000) are weight scenarios, not can counts, staffing or labor units.

## Cost (notebook 06)

- Cost per flight / per lb = **estimated allocation** from Form 41 fleet averages, not the observed bill for a flight.
- "Unused weight capacity" is not empty space, and its cost is not lost revenue.
- Cost-weighted miss is not savings.
- The UPS 2024 Q2 hours fix is an analyst adjustment, not an official BTS correction.

## Why the other models lost

- Why the other 4 models did worse on LAX-only data is a **hypothesis** (fewer examples per category, deep trees
  fitting noise). Not tested.

## Platforms

- Cluster vs Databricks run time is **not a speed contest** (the Databricks notebook also ran CV/TVS and permutation).
- "default parallelism: 2" is a Spark setting, not 2 machines.
- CrossValidator / TrainValidationSplit are demonstrations of Spark's tuning tools, not forward-forecast validation.

## Year-by-year backtest (2010-2023)

| Say | Don't say |
|---|---|
| "RF had lower WAPE than 'same as last month' in all 14 years of the 2010-2023 backtest." | "RF is the best model." (LR was lowest of all 8 in 9 years, RF in 4.) |
| "Linear Regression performed as well or better overall (pooled WAPE 0.0894 vs RF 0.0901); RF was lowest in 2020-2023." | "Only RF beats the baseline." (True in 2025, not in 2010-2023.) |
| "RF's advantage over 'last month' was not confined to 2025." | "2025 wasn't lucky." (Too definitive.) |
| "RF's gain over 'last month' was smaller in 2020-2023 than in 2011-2019." | Extending that trend to 03e's 2025 +8% (different training procedure), or giving a cause. |
| "Exploratory year-by-year backtest." | "Validated" / "proves it works" (designed after seeing 2024-25; timely-data assumption). |
| "14 of 14 years" as a consistency count. | As a significance test (neighboring years share training data). |
| "Training always ended before the test year (printed date checks)." | "The models never peeked ahead." (Not independently proven upstream; the backtest also uses today's revised BTS data.) |
| "The 2025 pattern resembles 2020-2023; the two evaluations used different procedures." | "2025 was unusual." |
| "Sample size alone is not an established explanation for the other models' weaker 2025 results." | "The small dataset broke the other models." |
| "GLR had the highest pooled WAPE; its code-check score didn't match 03e (unexplained)." | "GLR is the worst in every result" / a cause for the mismatch (e.g. "solver sensitivity"). |

## Out of scope (don't present as done)

- Rolling backtest across 2010-2023: DONE Nov 7 on Databricks (notebook 10, `results/rolling_backtest.md`). Not done: monthly retraining, other routes' populations.
- Network-wide training of all 5 models for the LAX design = not run, not planned.

## Seasonal baseline (notebook 03f, added Nov 14)

| Say | Don't say |
|---|---|
| "RF also beat a seasonally adjusted naive baseline in 2025 (0.1038 vs 0.1268) and 2024; in Jan-Jun 2026 they tied within RF's seed range. Added after review." | "RF's edge isn't seasonality." (Permutation still says it relies on seasonal clues.) |
| "Copying last year's monthly change was not enough to match RF in 2024-2025." | "RF beats every seasonal method." |
| "The seasonal rule may have copied the 2024 USPS ramp-up as if it were a season (hypothesis)." | Switching the main rule to `seasonal_add` for UPS after seeing results. |
