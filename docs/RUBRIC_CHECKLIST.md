# Rubric checklist (as of Nov 9, 2026)

For Edward and Soliman (paper + slides). "Where" points to what to cite or screenshot.

## Build: done

| Rubric item | Status | Where |
|---|---|---|
| Dataset over 2 GB | Done: 2.576 GB, 24 files, 22.0M clean rows | `data/size_report.txt`, `data/README.md` |
| PySpark data engineering | Done | notebooks 01, 02 |
| 4+ Spark ML algorithms | Done: 5 (LR, GLR Poisson, DT, RF, GBT) | notebook 03e; `results/03e_main_models.md` |
| Comparison tables | Done | `results/03e_main_models.md`, `results/09_spark_submit.md` |
| RMSE / R2 / other metrics | Done: WAPE, RMSE, MAE, R2 | 03e and cluster `model_scores.csv` |
| Computing time | Done | `results/03e_main_models.md` (Databricks), `results/09_spark_submit.md` (cluster) |
| CrossValidator + TrainValidationSplit | Done (Spark's built-in tools) | **03e Step 6 (LAX RF)**: use this one. Appendix 03c ran the same on the national RF; label it "national" if shown. |
| Permutation feature importance | Done | **03e Step 7 (LAX RF)**: use this one; `results/03e_main_models.md`. Appendix 03c = national RF, not for explaining the LAX model. |
| H/W and S/W specs | Done | `results/09_spark_submit.md` specs table. Databricks Serverless doesn't expose node type / worker count. |
| spark-submit on the lab cluster (YARN, HDFS) | Done Nov 7 | `spark_submit/`, `scripts/lax_models_submit.py` |
| Year-by-year backtest 2010-2023 (extra validation) | Done Nov 7 on Databricks (notebook 10) | `results/rolling_backtest.md`, `rolling_backtest/`, `figures/04_rolling_backtest_wape_by_year.png` |
| GitHub: markdown, ipynb, data directions | Done | this repo (`notebooks/*.ipynb`, `README.md`, `data/README.md`) |
| Raw data shareable for a rerun | Done Nov 9 | Team's exact files on Google Drive (link in `README.md` and `data/README.md`); setup steps in `README.md` |
| Notebook outputs saved | Done Nov 9 | `run_exports/` (every main notebook; see `run_exports/README.md`) |

## Still to do (team)

| Item | Owner | Notes |
|---|---|---|
| Term paper, 4-5 pages | Edward / Soliman | Needs **3 related-work papers** (missing = -30 points). Use `results/` and follow `docs/WORDING_RULES.md`. |
| Slides | Edward / Soliman | **28 pt** minimum font. Needs a **data URL slide** (BTS links in `data/README.md`) and a specs slide. |
| Tutorial markdown | Team | The "How to rerun" section of `README.md` may count; confirm with Dr. Woo whether a separate tutorial file is expected. |
| Add paper + slides to this repo | Team | Suggested: `paper/` and `slides/` folders. |
| Instructor topic approval | Daniel | Confirm Dr. Woo's approval is on record (he approved the UPS/FedEx LAX focus). |
| Check against the full grading rubric | Team | This checklist only covers the requirements we've seen (project instructions + items seen Oct 18). Compare the paper and slides with Dr. Woo's actual rubric. |
| GLR mismatch in the notebook 10 code check | Open (flag it) | GLR 0.1773 vs 03e 0.1807 (2025); unexplained. RF, LR, DT, GBT and baselines matched. Flag it in the paper; no rerun needed. |
| Export notebook 10 with outputs (HTML) | Done Nov 7 | `run_exports/10_rolling_backtest.html` |
| LAWA cross-check (UPS + FedEx vs LAX airport reports) | Done Nov 9 | Cargo within 1.7% for both carriers, 2021 and 2025. `results/appendix.md` section C; output in `run_exports/01_cell_G_lawa_cross_check.txt`. |
| **Confirm the 8 LAWA numbers** | Edward / Soliman | The LAWA numbers typed into notebook 01 cell G came from our Oct 18 reading of LAWA's yearly PDFs. Before the paper is final, open the [2021 and 2025 LAWA reports](https://www.lawa.org/lawa-investor-relations/statistics-for-lax/market-share-statistics) once and confirm the 8 numbers: UPS operations 1,424 / 2,054 and cargo 90.93M / 139.85M lbs; FedEx operations 10,110 / 5,854 and freight 360,496 / 223,204 tons (2021 / 2025). About a 10-minute job. If any differ, tell Daniel. |
| GLR score varies between runs | Paper (limits) | 2025 WAPE 0.1807 (03e), 0.1773 (notebook 10 check), 0.1782 (cluster); other 4 models reproduced exactly; cause not found. GLR is the weakest model in every run, so no conclusion changes. Suggested line in `results/rolling_backtest.md` / this table. |

## Suggested slide order (from the results)

1. Question + why it matters (UPS LAX ramp)
2. Data: BTS T-100, 2.58 GB, URL slide
3. Pipeline: Databricks 01-03e -> 09 export -> spark-submit on YARN/HDFS
4. Target + time split + baselines ("same as last month" is the bar)
5. Main results table (03e) + "lowest WAPE, not best on every measure"
6. Which clues the LAX RF relies on: 03e permutation importance (seasonal clues hurt most when shuffled; a plausible explanation, not a full account)
6b. Does it hold across years? Year-by-year backtest 2010-2023 (chart 04): RF beat last month 14/14; LR as good or better overall (lowest in 9 of 14 years); RF lowest 2020-2023
7. UPS LAX -> SDF case study: the route table, then the forecast chart
8. Cost per lb and unused capacity (estimates)
9. Cluster reproduction table + specs
10. Limits
