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
| Seasonal baseline check (extra validation) | Done Nov 14 on Databricks (notebook 03f) | `results/03f_seasonal_baseline.md`, `run_exports/03f_seasonal_baseline.txt`. RF 0.1038 vs seasonal rule 0.1268 (2025); tie in 2026 H1 |
| GitHub: markdown, ipynb, data directions | Done | this repo (`notebooks/*.ipynb`, `README.md`, `data/README.md`) |
| Raw data shareable for a rerun | Done Nov 9 | Team's exact files on Google Drive (link in `README.md` and `data/README.md`); setup steps in `README.md` |
| Notebook outputs saved | Done Nov 9 | `run_exports/` (every main notebook; see `run_exports/README.md`) |

## Still to do (team)

Team briefing with the full plan, paper outline and slide order: [`TEAM_BRIEFING.md`](TEAM_BRIEFING.md) (Nov 10).

| Item | Owner | Notes |
|---|---|---|
| Lab 10: PySpark CLI / spark-submit for the term project | Done Nov 7 | Lab 10 (Nov 10) asks for code run as a `.py` with spark-submit and data on HDFS; `lax_models_submit.py` did this on YARN with HDFS input. Data engineering on the 2.58 GB ran in PySpark on Databricks (approved by Dr. Woo Oct 20). Optional, only if Dr. Woo asks: `hdfs dfs -put` the 24 raw `.gz` files and screenshot `hdfs dfs -du -h`. |
| Due dates + full grading rubric | Team | Get both from Dr. Woo; this checklist only covers what we've seen. |
| Term paper, 4-5 pages | Edward / Soliman | Needs **3 related-work papers** (missing = -30 points). Use `results/` and follow `docs/WORDING_RULES.md`. |
| Slides | Edward / Soliman | **28 pt** minimum font. Needs a **data URL slide** (BTS links in `data/README.md`) and a specs slide. |
| Tutorial markdown | Team | The "How to rerun" section of `README.md` may count; confirm with Dr. Woo whether a separate tutorial file is expected. |
| Add paper + slides to this repo | Team | Suggested: `paper/` and `slides/` folders. |
| Instructor topic approval | Daniel | Confirm Dr. Woo's approval is on record (he approved the UPS/FedEx LAX focus). |
| Check against the full grading rubric | Team | This checklist only covers the requirements we've seen (project instructions + items seen Oct 18). Compare the paper and slides with Dr. Woo's actual rubric. |
| Export notebook 10 with outputs (HTML) | Done Nov 7 | `run_exports/10_rolling_backtest.html` |
| LAWA cross-check (UPS + FedEx vs LAX airport reports) | Done Nov 9 | Cargo within 1.7% for both carriers, 2021 and 2025. `results/appendix.md` section C; output in `run_exports/01_cell_G_lawa_cross_check.txt`. |
| Confirm the 8 LAWA numbers | Done Nov 9 | All 8 match LAWA's full-year 2021 and 2025 Airline Market Share Summary PDFs (UPS operations 1,424 / 2,054, cargo 90.93M / 139.85M lbs; FedEx operations 10,110 / 5,854, freight 360,496.3 / 223,203.6 tons). Table and PDF links: `results/appendix.md` section C. Cite the PDFs in the paper's data/verification section. |
| GLR score varies between runs | Paper (limits) | 2025 WAPE 0.1807 (03e), 0.1773 (notebook 10 check), 0.1782 (cluster); other 4 models reproduced exactly; cause not found. GLR is the weakest model in every run, so no conclusion changes. Put one line in the paper's limits section; no rerun needed. |

## Suggested slide order (from the results)

1. Question + why it matters (UPS LAX ramp)
2. Data: BTS T-100, 2.58 GB, URL slide
3. Pipeline: Databricks 01-03e -> 09 export -> spark-submit on YARN/HDFS
4. Target + time split + baselines ("same as last month" is the bar). **Add one line (Nov 14):** "RF also beat a seasonally adjusted baseline in 2025 (0.1038 vs 0.1268); in Jan-Jun 2026 they tied. Added after review." (`results/03f_seasonal_baseline.md`)
5. Main results table (03e) + "lowest WAPE, not best on every measure"
6. Which clues the LAX RF relies on: 03e permutation importance (seasonal clues hurt most when shuffled; a plausible explanation, not a full account)
6b. Does it hold across years? Year-by-year backtest 2010-2023 (chart 04): RF beat last month 14/14; LR as good or better overall (lowest in 9 of 14 years); RF lowest 2020-2023
7. UPS LAX -> SDF case study: the route table, then the forecast chart
8. Cost per lb and unused capacity (estimates)
9. Cluster reproduction table + specs
10. Limits
