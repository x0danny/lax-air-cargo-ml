# spark-submit run on the CIS 5560 lab cluster (Nov 7, 2026)

Evidence for [`results/09_spark_submit.md`](../results/09_spark_submit.md).

| File | What it is |
|---|---|
| `run.log` | Full console output of `spark-submit --master yarn lax_models_submit.py --input t100/lax_rows.parquet --output t100/out` (Spark 3.5.6, Python 3.6.8, YARN app `application_1788311557745_0645`, 2.4 min). The printed result tables start around line 150. |
| `model_scores_csv/model_scores.csv` | 72 rows: split x slice x model, with WAPE (average of seeds), best/worst seed WAPE, RMSE and MAE (thousands of lbs), R2, and % vs "same as last month". |
| `predictions_csv/predictions.csv` | 9,924 rows: every prediction (827 route-months x 12 model/seed combinations), with the actual `label` and `wt_lag1`. |

Spark wrote the CSVs as `part-00000-....csv` inside HDFS folders; they were renamed here for readability.

Columns in `model_scores.csv`: `split` (validate = 2024, test = 2025, demo_2026 = Jan-Jun 2026), `slice`
(UPS+FedEx LAX, UPS-LAX, FedEx-LAX), `model`, `rows`, `seeds`, `wape`, `wape_best`, `wape_worst`, `rmse_k`, `mae_k`, `r2`,
`vs_last_month_pct`.
