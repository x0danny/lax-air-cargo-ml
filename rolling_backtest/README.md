# Year-by-year backtest outputs (Databricks run, Nov 7, 2026)

Produced by [`notebooks/10_rolling_backtest.py`](../notebooks/10_rolling_backtest.py) on Databricks Free Edition
(Serverless). Write-up: [`results/rolling_backtest.md`](../results/rolling_backtest.md).

| File | What it is |
|---|---|
| `../run_exports/10_rolling_backtest.html` | The notebook exported from Databricks with all its outputs (open in a browser). |
| `databricks_run_output.txt` | Everything the notebook printed: code check, every year's date boundaries, chosen settings, yearly WAPE, and the final tables. |
| `code_check_vs_03e.csv` | Step 2: 03e's original setup re-run (2025 / 2026 H1 WAPE). Matches 03e. |
| `wape_by_year_ups_fedex.csv` | WAPE per year (2010-2023) for all 8 methods, UPS + FedEx LAX. |
| `pooled_ups_fedex.csv`, `pooled_ups.csv`, `pooled_fedex.csv` | All 14 years together: WAPE, RMSE (k lbs), % vs last month. |
| `wins_ups_fedex.csv`, `wins_ups.csv`, `wins_fedex.csv` | Years each method beat each baseline, years it was lowest of all 8, median yearly % vs last month. |

The CSVs were copied from the printed tables in `databricks_run_output.txt` (no recalculation). The full prediction
tables are in Databricks: `t100_rolling_predictions`, `t100_rolling_tuning`, `t100_rolling_chosen`,
`t100_rolling_by_year`, `t100_rolling_pooled`, `t100_rolling_check`.
