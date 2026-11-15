# Databricks runs, exported with their outputs

Download a file and open it in a browser to see every cell and what it printed, exactly as it ran.

| File | Notebook | Run | What to look for |
|---|---|---|---|
| `01_ingest_clean.html` | 01 | Oct 18 | Row counts per table, overlap-month check |
| `01_cell_G_lawa_cross_check.txt` | 01, cell G only | Nov 9 | UPS + FedEx yearly totals vs LAX airport (LAWA) reports; cargo within 1.7% |
| `02_features_labels.html` | 02 | Oct 18 | Calendar checks (all 0), coverage 9f, baseline scores |
| `03_models.html` | 03 (national) | Oct 18 | National models; prepares `t100_model_prepped` |
| `03b_score_july2026.html` | appendix 03b | Oct 18 | July 2026 frozen check |
| `03c_cv_tvs_permutation.html` | appendix 03c (national) | Oct 18 | CV / TVS / permutation on the national RF |
| `03d_broad_vs_local.html` | appendix 03d | Oct 20 | RF on 5 training populations / clue sets, same LAX scoring rows; tables in `results/appendix.md` section A2 |
| `03f_seasonal_baseline.txt` | 03f | Nov 14 | Text copy of the run (all checks passed); seasonal baseline vs RF, verdict table, SDF months. Tables in `results/03f_seasonal_baseline.md` |
| `04_case_study.html` | appendix 04 (national) | Oct 18 | National-model charts |
| **`03e_lax_only_models.html`** | **03e (main)** | Oct 22 | `ALL DATA CHECKS PASSED`; RF 0.1038 vs last month 0.1128 (+8.0%) in 2025; LAX CV/TVS and permutation |
| `06_form41_cost.html` | 06 (final) | Oct 22-23 | Cost per hour, LAX $/lb, with the UPS 2024 Q2 hours adjustment (UPS 2024 LAX $63.4M) |
| `06_form41_cost_before_hours_adjustment.html` | 06 (earlier run) | Oct 22 | Same before the adjustment (UPS 2024 LAX $70.7M). Kept because `results/06_cost.md` reports both. |
| **`08_lax_sdf_walkthrough.html`** | **08** | Nov 7 | UPS LAX -> SDF month table; RF 0.0783 vs last month 0.1018 in 2025 |
| `09_export_lax_rows.html` | 09 | Nov 7 | 7,268 rows, 77 columns, cap 263,327,936 |
| **`10_rolling_backtest.html`** | **10** | Nov 7 | Code check vs 03e; 14 yearly runs; pooled and yearly tables |

The Oct 18 runs of 01-03 are the last saved outputs for those notebooks; their tables feed everything after them.
