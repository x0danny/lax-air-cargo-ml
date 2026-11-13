# Paper kit: every result as a CSV, grouped by experiment

For Edward and Soliman (Nov 13, 2026). Everything you need to write the paper and build the slides. **Nothing here is
new:** each table was pulled straight from `results/*.md` (which come from saved run output in `run_exports/`), and the
files marked `_raw` are copied as-is from the real runs. Open any CSV in Excel or Google Sheets.

Before you write a sentence about any of these numbers, check it against [`docs/WORDING_RULES.md`](../docs/WORDING_RULES.md).
The plan for the paper and slides is in [`docs/TEAM_BRIEFING.md`](../docs/TEAM_BRIEFING.md).

Score used everywhere: **WAPE** = total absolute forecast miss / total actual pounds. Lower is better.
"% less error" always means compared with **"same as last month"** unless the file says otherwise.

## The 4 experiments

| # | Experiment | Question it answers | Notebook | Paper section | Slide |
|---|---|---|---|---|---|
| 1 | **Main model comparison** | Do 5 Spark ML models beat 3 simple baselines on UPS/FedEx LAX routes in 2025 and early 2026? | 03e | Results (main) | 5, 6 |
| 2 | **Training population test** | Does training on more routes (all U.S., all airports, all carriers at LAX) help LAX forecasts? | 03 + 03d | Method (why LAX-only) + Limits | Appendix / Q&A |
| 3 | **Year-by-year backtest 2010-2023** | Is the result just a 2025 fluke? | 10 | Results | 7 |
| 4 | **Cluster reproduction (spark-submit on YARN/HDFS)** | Does it run outside Databricks and give the same answers? | 09 + `scripts/lax_models_submit.py` | Platform | 9 (specs) |

Plus three supporting analyses: the **UPS LAX -> SDF case study** (notebook 08), the **Form 41 cost layer** (06), and
the **LAWA data check** (01 cell G).

## Files

### Data (paper section 3, slide 2)

| File | What it is |
|---|---|
| `data_a_size_by_table.csv` | 3 T-100 tables: GB, raw rows, clean rows (total 2.576 GB, 22,004,749 clean rows) |
| `data_b_row_funnel.csv` | 22.4M raw -> 22.0M clean -> 1,160,994 route-months -> 7,268 LAX rows -> 6,441 training rows |
| `data_c_lax_rows_model_table.csv` | The actual table the models used: 7,268 UPS/FedEx LAX route-months x 77 columns (5.6 MB). Column meanings: notebook 02. Don't call these "flight records"; they're monthly totals |
| `check_lawa_t100_vs_lax_airport.csv` | T-100 vs LAX airport (LAWA) reports: cargo within 1.7% (UPS + FedEx, 2021 + 2025) |

The raw 24 T-100 files (2.58 GB) are too big for GitHub: Google Drive link in [`data/README.md`](../data/README.md).

### Experiment 1: main model comparison (03e)

| File | What it is |
|---|---|
| `exp1_main_models_a_settings_picked_on_2024.csv` | Each model's winning setting, chosen on 2024 |
| `exp1_main_models_b_wape_2025_2026.csv` | **The main results table** (5 models + 3 baselines, 2025 and Jan-Jun 2026, both / UPS / FedEx) |
| `exp1_main_models_c_wape_vs_rmse.csv` | Where RF wins on WAPE but not RMSE |
| `exp1_main_models_d_permutation_importance.csv` | What the RF leans on (seasonal clues most) |
| `exp1_main_models_e_wape_tidy_for_charts.csv` | Same as `b`, one number per row, ready for a chart. Its % column is recalculated from the rounded WAPEs, so it can differ by 0.1 from `b`: **quote `b` in the paper** |

### Experiment 2: training population (03, 03d)

| File | What it is |
|---|---|
| `exp2_training_population_a_national_vs_lax_only_5_models.csv` | All 5 models trained on all U.S. routes vs LAX-only, scored on the same LAX rows |
| `exp2_training_population_b_rf_5_versions_03d.csv` | RF with 5 training populations / clue sets. Two beat our main setup on combined 2025 WAPE (not on UPS), so **we don't claim our setup is optimal** |
| `exp2_training_population_c_national_models_03.csv` | National models scored on all U.S. routes (appendix) |

### Experiment 3: year-by-year backtest 2010-2023 (10)

| File | What it is |
|---|---|
| `exp3_backtest_a_method.csv` | How each year was trained and scored (example: 2010) |
| `exp3_backtest_b_pooled_14_years.csv` | Pooled WAPE and RMSE over all 14 years: **LR 0.0894, RF 0.0901, last month 0.1194** |
| `exp3_backtest_c_wins_out_of_14.csv` | How many years each method beat each baseline: RF and LR beat last month 14/14 |
| `exp3_backtest_d_wape_by_year.csv` | WAPE for every year and method (the data behind `figures/04`) |
| `exp3_backtest_e/f/g/h_*_raw.csv` | Raw run output: pooled (both / UPS / FedEx) and win counts |

### Experiment 4: cluster reproduction (09)

| File | What it is |
|---|---|
| `exp4_cluster_a_specs.csv` | **Specs slide**: Spark/Python versions, mode, fit seconds, total time (2.4 min) |
| `exp4_cluster_b_wape_cluster_vs_databricks.csv` | Cluster vs Databricks WAPE: RF 0.1035 vs 0.1038; DT, LR match to 4 decimals |
| `exp4_cluster_c_rf_by_carrier.csv` | UPS and FedEx separately (UPS "about 15-18% better") |
| `exp4_cluster_d_model_scores_raw.csv` | Raw cluster output: WAPE, RMSE, MAE, R2 for every model, slice and split |

### Case study: UPS LAX -> SDF (08)

| File | What it is |
|---|---|
| `case_sdf_a_route_by_year.csv` | The route in 2023/2024/2025: pounds, freight vs mail, departures, how full by weight |
| `case_sdf_b_wape_by_method.csv` | Every method's WAPE on this one route, 2024 / 2025 / 2026 H1 |

### Cost layer (06): estimates, not UPS's real bill

| File | What it is |
|---|---|
| `cost_a_per_airborne_hour_2025.csv` | Form 41 cost per airborne hour by aircraft type, UPS vs FedEx |
| `cost_b_lax_cost_per_lb.csv` | LAX estimated cost, pounds, $/lb, % unused weight capacity (2018, 2025, 2026 H1) |
| `cost_c_cost_weighted_miss_appendix.csv` | Forecast miss in dollars (appendix only; not "savings") |

### Figures (already made, in [`figures/`](../figures/))

| File | Use it for |
|---|---|
| `01_ups_lax_sdf_monthly_freight_mail.png` | SDF case: freight vs mail by month |
| `02_ups_vs_fedex_lax_yearly.png` | UPS vs FedEx at LAX over the years |
| `03_lax_sdf_forecast_vs_actual_LAX_RF.png` | SDF forecast vs actual (slide 8) |
| `04_rolling_backtest_wape_by_year.png` | Backtest by year (slide 7) |

`figures/appendix_national/` = the national model's charts. Label them "national model" if you use them; don't use them
to explain the LAX model.
