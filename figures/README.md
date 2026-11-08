# Figures

## OK for the main slides (data only, no model)

| File | What it shows | Notes |
|---|---|---|
| `01_ups_lax_sdf_monthly_freight_mail.png` | UPS LAX -> SDF pounds per month, freight vs mail, 2019 - Jun 2026 (+ July 2026 actual) | From notebook 04 (G/P flights). The two contract labels at the top overlap; fix in the slide or re-draw. Say "mail jumped the month UPS won the contract", not "the contract caused it". |
| `02_ups_vs_fedex_lax_yearly.png` | UPS vs FedEx total pounds per year at LAX, in + out, 2005-2025 | From notebook 04. The x-axis shows decimal years (2007.5); cosmetic. |

## Main model chart (LAX-trained models, notebook 08)

| File | What it shows | Notes |
|---|---|---|
| `03_lax_sdf_forecast_vs_actual_LAX_RF.png` | **The main SDF chart.** UPS LAX -> SDF, Jan 2024 - Jun 2026: actual vs "same as last month", the 12-month average, and Random Forest (3 faint individual runs + their average). Models trained on UPS + FedEx LAX routes, 2003-2023 (notebook 03e). | The bold green line is the 3-run average **for display only**; scores are per run, then averaged (`results/08_ups_lax_sdf.md`). The chart's "2025 test" label = the 2025 exploratory backtest. What to point at: RF below the actual every month Apr-Oct 2024; Jan and Dec 2025, where RF was much closer than "last month"; flat months (e.g. May 2025) where "last month" was closer. |

## Year-by-year backtest chart

| File | What it shows | Notes |
|---|---|---|
| `04_rolling_backtest_wape_by_year.png` | WAPE by year 2010-2023 for all 5 models and 2 baselines, each year trained only on earlier years | From `scripts/summarize_rolling_backtest.py`. Point at: RF (green) below "last month" (black dashed) every year; LR (blue) close to RF throughout and ahead before 2016; RF lowest 2020-2023. |

## Appendix only: these use the NATIONAL model (notebook 03), not the main LAX model (03e)

Made by notebook 04 on Oct 18 from the national Random Forest (trained on all U.S. routes). Their numbers do **not**
match the main results table. Don't use them to describe the LAX-trained models. If shown, label them "national model".

| File | What it shows | Why it's appendix |
|---|---|---|
| `appendix_national/03_lax_sdf_forecast_vs_actual_NATIONAL_RF.png` | LAX -> SDF, national RF vs "same as last month", Jan 2024 - Jul 2026 | Superseded by `03_lax_sdf_forecast_vs_actual_LAX_RF.png` (notebook 08, LAX RF). Use that one. |
| `appendix_national/04_model_comparison_2025_NATIONAL.png` | 2025 WAPE by model: all U.S. routes, UPS-LAX, FedEx-LAX (national models) | Different models and slices from 03e (e.g. "all routes" = all U.S. routes). Title says "test"; we call 2025 an exploratory backtest. |
| `appendix_national/05_feature_importance_NATIONAL_RF.png` | Permutation vs tree importance, national RF (notebooks 03c / 03) | Not the LAX RF. LAX permutation results are in `results/03e_main_models.md` (no chart yet). |
| `appendix_national/06_july_2026_check_NATIONAL_RF.png` | July 2026: June vs frozen forecast vs actual, biggest UPS/FedEx LAX routes | National RF frozen Oct 17; one month; appendix check (`results/appendix.md`, section B). |

## Still missing

- `walkthrough_5x_lax_sdf.csv` from notebook 08 (the numbers behind chart 03), in the Databricks volume
  `/Volumes/workspace/default/t100_raw/figures/`. Optional.
- A bar chart of the 03e main results and the LAX permutation importance (not drawn yet; could be made from
  `results/03e_main_models.md` or `spark_submit/model_scores_csv/`).
