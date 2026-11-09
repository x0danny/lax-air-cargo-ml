# Data directions

The raw data is **not** in this repo (2.58 GB). Everything here is public and free from the U.S. Bureau of
Transportation Statistics (BTS). No UPS or FedEx internal data is used.

## What's in this folder

| File | What it is |
|---|---|
| `lax_rows.parquet` | The 7,268 model-ready UPS + FedEx LAX route-months that notebook 03e trained and scored on (77 columns), exported by notebook 09. Splits: train 6,441 / 2024 323 / 2025 354 / 2026 H1 150. Includes `cap_lbs` = 263,327,936 (the prediction safety cap). This is the input to `scripts/lax_models_submit.py`. |
| `size_report.txt` | Output of `scripts/t100_setup.sh` on Oct 13, 2026: 24 of 24 files, **2.576 GB (2.399 GiB)**, 22,420,956 raw rows, 22,004,749 clean rows. Proof of the >2 GB requirement. |

## 1. T-100 (the main data, 24 files)

**Where:** <https://www.bts.gov/airline-data-downloads>. Use the **World Area Code (WAC)** versions of:

| Table | BTS name | File names start with | Columns | Size | Clean rows |
|---|---|---|---|---|---|
| Domestic segment | Data Bank 28DS | `db28seg.dd.wac` | 28 | 1.449 GB | 11,285,548 |
| Domestic market | Data Bank 28DM | `db28mkt.dd.wac` | 19 | 0.747 GB | 7,878,931 |
| International segment | Data Bank 28IS | `db28seg.fd.wac` | 28 | 0.380 GB | 2,840,270 |
| **Total** | | | | **2.576 GB** | **22,004,749** |

Direct page for the domestic segment table:
<https://www.bts.gov/browse-statistical-products-and-data/bts-publications/data-bank-28ds-t-100-domestic-segment-data>

For each table, download these 8 files (the exact URLs are listed in `scripts/t100_all.sh`):

| Years | Example file (domestic segment) |
|---|---|
| 1990-2000 | `db28seg.dd.wac.1990.2000.zip` |
| 2001-2010 | `db28seg.dd.wac.2001.2010.zip` |
| 2011-2020 | `db28seg.dd.wac.2011.2020.zip` |
| 2021-2022 | `db28seg.dd.wac.2021.2022.zip` |
| 2023 | `DB28SEG.DD.WAC.202301.202312.REL01.04MAR2024.zip` |
| 2024 | `DB28SEG.DD.WAC.202401.202412.REL01.04MAR2025.zip` |
| 2025 | `DB28SEG.DD.WAC.202501.202512.REL01.03MAR2026.zip` |
| Jul 2025 - Jun 2026 | `DB28SEG.DD.WAC.202507.202606.REL01.03SEP2026.zip` |

**Download in a browser.** BTS refused scripted downloads (HTTP 403), so `t100_all.sh` may fail at the download
step. If it does, click the links by hand and run the script again (it skips what it already has).

**Steps:**
1. Download the 24 zips into `~/Downloads`.
2. Unzip them (Spark can't read `.zip`).
3. Run `bash scripts/t100_setup.sh`. It moves the `.asc` files into `~/t100_project/raw/{domestic_segment, domestic_market, international_segment}/` and writes `size_report.txt`.
4. Upload the three folders to the Databricks Volume `/Volumes/workspace/default/t100_raw/`.

**Overlapping months:** the last two files both contain Jul-Dec 2025. Notebook 01 keeps each month from one file only
(the newer one, which has BTS's revisions). That is the difference between 22,420,956 raw and 22,004,749 clean rows.

**What one row means:** one carrier x route x aircraft type x service class **for a whole month** (monthly aggregated
totals, not individual flights). A box going LAX -> SDF -> JFK is counted on both legs, so totals are pounds moved, not
unique shipments. The **market** table is BTS's on-flight market (where traffic was loaded and unloaded while the flight
number stayed the same). It does not show a package's full journey or final destination.

## 2. Form 41, Schedule P-5.2 (cost layer, notebook 06 only)

**Where:** the BTS **"Form 41 Financial DB10"** data page on bts.gov. Download the four ZIP archives labeled
**December 2019, December 2021, December 2023 and December 2025**:

| Coverage | Download link label | File inside the ZIP |
|---|---|---|
| 2018-2019 | December 2019 | `db10.201801.201912.asc` |
| 2020-2021 | December 2021 | `db10.202001.202112.asc` |
| 2022-2023 | December 2023 | `db10.202201.202312.asc` |
| 2024-2025 | December 2025 | `db10.202401.202512.asc` |

**Steps:**
1. Download those four ZIPs only. Each covers two years; adding the in-between quarterly downloads could
   introduce overlapping records.
2. Unzip them and keep the four `.asc` files (pipe-separated, no header).
3. Upload the `.asc` files to the Databricks volume folder `/Volumes/workspace/default/form41_raw/`.
4. In notebook 06, `FORM41_PATH = "/Volumes/workspace/default/form41_raw/"` must point to that folder.
5. Notebook 06 keeps only Schedule P-5.2 rows (`sched_type = "P"`, `sched_num = "05"`, `sched_sub = "2"`).

The links currently on the BTS page were checked to point to these files, but their contents were not compared
with our original copies. BTS can revise data, so for an exact match use the team's original files (section 4).

## 3. July 2026 check (appendix notebook 03b only)

The BTS 28DS file released Oct 2, 2026 (`DB28SEG.DD.WAC.202508.202607.REL01.02OCT2026.zip`, Aug 2025 - Jul 2026).
Upload it to `/Volumes/workspace/default/t100_raw/july_check/domestic_segment/`, **not** the main folder (training
data stays frozen at June 2026).

## 4. The team's original files (exact copies of what we ran)

BTS can revise past data, so a fresh download may differ slightly from what we used. The original downloads are kept
by Daniel (the 24 T-100 files as `.asc.gz`, about 350 MB in total, plus the four Form 41 `.asc` files, about 47 MB).
Spark reads the `.gz` files directly, so they can be uploaded to `t100_raw/` as they are.

**Shared copy (Google Drive, view-only):** <https://drive.google.com/drive/folders/1BztwA-x7Ka_CnKX1P8x16fETiZ78XmKj?usp=sharing>

Inside the `for_team` folder:
- `t100_raw/` (24 `.asc.gz` files in `domestic_market/`, `domestic_segment/`, `international_segment/`).
  Upload the three subfolders as they are to `/Volumes/workspace/default/t100_raw/`.
- `form41_raw/` (4 `.asc` files). Upload to `/Volumes/workspace/default/form41_raw/`.

Upload either the `.gz` files or unzipped `.asc` files to `t100_raw/`, not both: notebook 01 reads every file in each
subfolder. Each `.gz` file was checked to unzip to exactly the same bytes as the `.asc` file we ran on.

Note: the BTS "T-100" yearly CSV downloads from the TranStats table pages are a different export and are not the
files this pipeline reads.

## Outside cross-checks used (not loaded into Spark)

- LAWA (LAX airport) market share statistics: <https://www.lawa.org/lawa-investor-relations/statistics-for-lax/market-share-statistics>.
  Notebook 01 cell G compares UPS and FedEx yearly totals (2021, 2025): cargo within 1.7%. Output and table:
  `run_exports/01_cell_G_lawa_cross_check.txt`, `results/appendix.md` section C.
- USPS OIG report on postal air transportation: <https://www.uspsoig.gov/sites/default/files/reports/2025-06/25-022-r25.pdf>
