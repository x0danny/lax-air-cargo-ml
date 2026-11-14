# Reproduction on the CIS 5560 lab cluster: spark-submit, YARN, HDFS (Nov 7, 2026)

Present this as a separate **reproduction** table. The main numbers stay the Databricks 03e results and the SDF case study.

## What was run

```bash
spark-submit --master yarn lax_models_submit.py --input t100/lax_rows.parquet --output t100/out
```

- Input: [`data/lax_rows.parquet`](../data/lax_rows.parquet), exported by notebook 09 from `t100_lax_rows`
  (7,268 rows, 77 columns, including `cap_lbs` = 263,327,936), copied to HDFS under `t100/`.
- No `--tune`: the script used the settings 03e picked on 2024.
- YARN application `application_1788311557745_0645`, queue `root.default`.
- Outputs (in [`spark_submit/`](../spark_submit/)): `model_scores_csv` (72 score rows) and `predictions_csv`
  (827 predictions per model + seed, 9,924 rows, no blanks or NaN). Full console output: `run.log`.

## Specs (for the specs slide)

| | Lab cluster | Databricks (03e) |
|---|---|---|
| Platform | Oracle Cloud Hadoop/Spark cluster (ODH 2.2.1) | Databricks Free Edition, Serverless |
| Nodes | 1 master/login node + **3 YARN worker nodes** | Not shown by Databricks Serverless |
| Master/login node | Oracle VM.Standard.E4.Flex: 3 OCPUs = 6 vCPUs (AMD EPYC 7J13), 32 GB RAM, Oracle Linux 8.10 | - |
| Worker nodes (YARN capacity) | 3 workers x 4 vcores + 25,600 MB each = **12 vcores, 75 GB total** for Spark jobs (checked on one worker with `yarn node -status`; the other two assumed the same) | - |
| HDFS storage | 390.2 GB total, 356.8 GB free (Nov 14, 2026) | - (Unity Catalog Volume) |
| Spark | 3.5.6 (Scala 2.12.18) | 4.2.0 |
| Hadoop | 3.4.1 | - |
| Java | 1.8.0_471 | - |
| Python | 3.6.8 | 3.12 |
| Mode | spark-submit, YARN, HDFS input | Notebook, Serverless |
| Spark executors (from `run.log`) | Dynamic allocation; 1 core + 1 GB per executor; YARN max 25,600 MB per container | - |
| Fit seconds (6,441 rows) | LR 6.9, GLR 8.1, DT 3.0, RF 3.4 / 3.1 / 3.0, GBT 22.3 / 20.2 / 19.5 | LR 13.8, GLR 15.5, DT 4.8, RF 5.9, GBT 47.7 |
| Total | **2.4 min** (fit + score only) | 15-30 min (also ran CV / TVS and permutation importance) |

"default parallelism: 2" in the log is a Spark setting, **not** the number of worker machines. Don't call it 2 nodes.
Don't present the run times as a speed contest: the Databricks notebook did much more work.

## Data check: exact match

Train 6,441 (UPS 1,323 / FedEx 5,118, 242 routes); scoring 323 / 354 / 150. 2025 "last month" WAPE 0.1128 and 2026
0.1059, both equal to Databricks. (Counts and baselines are consistency checks, not a row-by-row audit.)

## WAPE, UPS + FedEx LAX: cluster vs Databricks

| Model | 2025 cluster | 2025 Databricks | 2026 cluster | 2026 Databricks |
|---|---|---|---|---|
| Random Forest | 0.1035 (+8.3%) | 0.1038 (+8.0%) | 0.0823 (+22.3%) | 0.0832 (+21.4%) |
| Decision Tree | 0.1288 | 0.1288 | 0.1288 | 0.1288 |
| Linear Regression | 0.1416 | 0.1416 | 0.1020 | 0.1020 |
| GBT | 0.1440 | 0.1404 | 0.1303 | 0.1251 |
| GLR (Poisson) | 0.1782 | 0.1807 | 0.1626 | 0.1637 |
| same as last month | 0.1128 | 0.1128 | 0.1059 | 0.1059 |
| 12-month average | 0.1537 | 0.1537 | 0.0866 | 0.0866 |

- **Decision Tree and Linear Regression matched to 4 decimals.** That is consistent with the cluster running the same
  pipeline on the same rows. It does **not** prove identical execution. Models without a random seed are not guaranteed
  to match across environments (different Spark versions can use different solvers and numeric details), so don't
  explain the match as "they have no randomness"; report it as an observed match.
- RF is within 0.001. GBT and GLR differ more. **The causes were not isolated.** Possible causes include random
  subsampling / partitioning and solver differences between Spark 3.5 and 4.2, but none of these was tested.
- Safe summary: "The job ran successfully on YARN, the reported data checks matched, and the forecasting results were
  broadly similar to Databricks." Don't say "same answers" or "identical".

## By carrier: Random Forest vs "same as last month"

| | 2025 cluster | 2025 Databricks | 2026 cluster | 2026 Databricks |
|---|---|---|---|---|
| UPS-LAX | 0.1180 (+15.1%) | 0.1144 (+17.6%) | 0.0873 (+22.4%) | 0.0879 (+21.9%) |
| FedEx-LAX | 0.0989 (+5.5%) | 0.1005 (+3.9%) | 0.0806 (+22.2%) | 0.0817 (+21.2%) |

## WAPE vs RMSE (cluster run)

| Comparison | WAPE winner | RMSE winner |
|---|---|---|
| All LAX 2025 | RF 10.35% vs last month 11.28% | RF 320.1k vs 331.7k (both) |
| UPS 2025 | RF 11.8% vs 13.9% | RF 240.4k vs 299.5k (both) |
| FedEx 2025 | RF 9.89% vs 10.46% | last month 348.6k vs RF 357.5k |
| All LAX 2026 | RF 8.23% | 12-month avg 281.9k vs RF 316.4k |
| UPS 2026 | 12-month avg 8.54% vs RF 8.73% | 12-month avg 194.0k vs RF 232.5k |

WAPE = total absolute forecast error / total actual pounds. RMSE punishes big single misses more. RF's typical miss is smaller, but in
some periods it makes a few bigger misses than the simple methods.

## Wording

- "RF had the lowest WAPE overall: about 8% less error than last month in 2025, on both systems."
- UPS 2025: "about 15-18% better" (15.1% cluster, 17.6% Databricks). Don't present one exact UPS number as fixed.
- Don't say "RF was the best model" without "by WAPE", and mention the RMSE exceptions.
