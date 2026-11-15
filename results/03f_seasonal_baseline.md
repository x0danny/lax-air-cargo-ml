# 03f - Seasonal baseline (Databricks, Nov 14, 2026)

**Question:** RF's 2025 edge came mostly from January and December, and permutation importance says it leans on
seasonal clues. Does a free seasonal rule do as well?

**Added after review**, after 2025 results had been seen. Nothing is trained: the notebook reads 03e's saved
predictions. The rules below were fixed in the notebook before it ran. Output: [`run_exports/03f_seasonal_baseline.txt`](../run_exports/03f_seasonal_baseline.txt).

| Guess | Formula | Role |
|---|---|---|
| `seasonal_ratio` | last month x (same month last year / the month before that, last year), ratio limited to 0.5-2.0 | **main** |
| `seasonal_add` | last month + (same month last year - the month before that, last year) | check |
| `seasonal_ratio_nocap` | main guess without the 0.5-2.0 limit | check |

Example (row forecasting Jan 2025): Dec 2024 x (Jan 2024 / Dec 2023). If the route had no flights 13 months back, the
guess falls back to last month. All guesses kept between 0 and the models' cap (263,327,936 lbs).

**Verdict rule (fixed before running):** main guess vs RF's best-worst seed range. Below the range = seasonal wins;
inside = tie; above = RF wins.

## Checks
- Cap 263,327,936; rows 323 / 354 / 150; `wt_lag1` and `wt_lag12` rebuilt with the same lookup: 0 mismatches;
  827 rows per model+seed.
- 2025 last month 0.1128 and RF 0.1038, matching 03e.
- Fell back to last month (no flights 13 months back): 2024 114/323, 2025 119/354, 2026 H1 38/150.
  Ratio hit a limit: 21 / 36 / 17.

## WAPE (RF = mean of 3 seeds [best-worst])

| Period / slice | RF | seasonal_ratio | seasonal_add | last month | 12-mo avg | Verdict |
|---|---|---|---|---|---|---|
| 2025 both | **0.1038** [.1018-.1058] | 0.1268 | 0.1379 | 0.1128 | 0.1537 | RF beats seasonal |
| 2025 UPS | **0.1144** [.1116-.1176] | 0.1255 | 0.1160 | 0.1389 | 0.1540 | RF beats seasonal |
| 2025 FedEx | **0.1005** [.0987-.1032] | 0.1273 | 0.1448 | 0.1046 | 0.1536 | RF beats seasonal |
| 2026 H1 both | 0.0832 [.0800-.0852] | 0.0836 | 0.0842 | 0.1059 | 0.0866 | Tie |
| 2026 H1 UPS | 0.0879 [.0851-.0914] | 0.0957 | 0.0923 | 0.1125 | **0.0854** | RF beats seasonal |
| 2026 H1 FedEx | 0.0817 [.0783-.0837] | **0.0796** | 0.0816 | 0.1037 | 0.0870 | Tie |
| 2024 both (validate) | **0.1079** [.1066-.1088] | 0.1476 | 0.1513 | 0.1285 | 0.1590 | (RF lower) |

- 2025 both carriers: RF had 18.1% less error than the seasonal rule (1 - 0.1038 / 0.1268).
- The seasonal rule did **worse than "same as last month"** in 2024 and 2025 (both carriers) and better in 2026 H1.
- UPS 2025: the check version `seasonal_add` (0.1160) falls inside RF's seed range. It is reported as a check only;
  the main rule was fixed beforehand.

## UPS LAX -> SDF, 2025 (misses in M lbs; RF = average of the 3 seeds' misses)

| Month | Last month | Seasonal | RF |
|---|---|---|---|
| Jan | 1.41 | **0.11** | 0.42 |
| Feb | **0.14** | 0.51 | 0.15 |
| Mar | 1.00 | **0.03** | 1.01 |
| Apr | 0.89 | **0.12** | 1.01 |
| May | **0.01** | 0.64 | 0.25 |
| Jun | 0.91 | 1.06 | **0.72** |
| Jul | 0.55 | **0.23** | 0.48 |
| Aug | **0.02** | 1.60 | 0.04 |
| Sep | **0.32** | 0.96 | 0.35 |
| Oct | 0.53 | 1.12 | **0.38** |
| Nov | 0.53 | **0.16** | 0.57 |
| Dec | 1.05 | **0.22** | 0.28 |

SDF 2025 WAPE: RF 7.83%, seasonal 9.36%, last month 10.18%.

The seasonal rule had the smallest miss in January and December (and March, April, July, November) but the largest
in May, June and August-October. Plausible explanation, not tested: it copies last year's month-to-month changes,
and on SDF in 2024 many of those were the USPS mail ramp-up, not a repeating season.

## Wording
| Say | Don't say |
|---|---|
| "RF also beat a seasonally adjusted naive baseline in 2025 (WAPE 0.1038 vs 0.1268) and 2024; in Jan-Jun 2026 the two tied within RF's seed range (0.0832 vs 0.0836). This baseline was added after review." | "RF's edge isn't seasonality." (Permutation still says RF relies on seasonal clues.) |
| "Copying last year's monthly change was not enough to match RF in 2024-2025." | "RF beats every seasonal method." (Only one rule, with two checks, was tested.) |
| "The seasonal rule may have copied the 2024 USPS ramp-up as if it were a season (hypothesis)." | "The USPS contract broke the seasonal rule." |
