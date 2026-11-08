# Figures

## OK for the main slides (data only, no model)

| File | What it shows | Notes |
|---|---|---|
| `01_ups_lax_sdf_monthly_freight_mail.png` | UPS LAX -> SDF pounds per month, freight vs mail, 2019 - Jun 2026 (+ July 2026 actual) | From notebook 04 (G/P flights). The two contract labels at the top overlap; fix in the slide or re-draw. Say "mail jumped the month UPS won the contract", not "the contract caused it". |
| `02_ups_vs_fedex_lax_yearly.png` | UPS vs FedEx total pounds per year at LAX, in + out, 2005-2025 | From notebook 04. The x-axis shows decimal years (2007.5); cosmetic. |

## Appendix only: these use the NATIONAL model (notebook 03), not the main LAX model (03e)

Made by notebook 04 on Oct 18 from the national Random Forest (trained on all U.S. routes). Their numbers do **not**
match the main results table. Don't use them to describe the LAX-trained models. If shown, label them "national model".

| File | What it shows | Why it's appendix |
|---|---|---|
| `appendix_national/03_lax_sdf_forecast_vs_actual_NATIONAL_RF.png` | LAX -> SDF, national RF vs "same as last month", Jan 2024 - Jul 2026 | The main SDF chart should come from notebook 08 (`walkthrough_5x_lax_sdf.png`, LAX RF, 3 seeds). Not in the repo yet. |
| `appendix_national/04_model_comparison_2025_NATIONAL.png` | 2025 WAPE by model: all U.S. routes, UPS-LAX, FedEx-LAX (national models) | Different models and slices from 03e (e.g. "all routes" = all U.S. routes). Title says "test"; we call 2025 an exploratory backtest. |
| `appendix_national/05_feature_importance_NATIONAL_RF.png` | Permutation vs tree importance, national RF (notebooks 03c / 03) | Not the LAX RF. LAX permutation results are in `results/03e_main_models.md` (no chart yet). |
| `appendix_national/06_july_2026_check_NATIONAL_RF.png` | July 2026: June vs frozen forecast vs actual, biggest UPS/FedEx LAX routes | National RF frozen Oct 17; one month; appendix check (`results/appendix.md`, section B). |

## Still missing

- `walkthrough_5x_lax_sdf.png` (+ `.csv`) from notebook 08: the main SDF forecast chart (LAX RF). It's in the
  Databricks volume `/Volumes/workspace/default/t100_raw/figures/`.
- A bar chart of the 03e main results and the LAX permutation importance (not drawn yet; could be made from
  `results/03e_main_models.md` or `spark_submit/model_scores_csv/`).
