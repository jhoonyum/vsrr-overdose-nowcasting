# Nowcasting Provisional Drug Overdose Deaths

ADSP 32021 Machine Learning Operations and Inference Engineering, Autumn 2026 — Final Project
Team: Hoon Yum, Abdulrahman Albaqami

CDC/NCHS publishes provisional 12-month counts of drug overdose deaths by jurisdiction every month ([VSRR Provisional Drug Overdose Death Counts](https://data.cdc.gov/National-Center-for-Health-Statistics/VSRR-Provisional-Drug-Overdose-Death-Counts/xkb8-kh2a), dataset `xkb8-kh2a`). The most recent counts are incomplete because many deaths are still under investigation, and they are revised upward as records close. This project predicts the final count from a provisional release, and will wrap the model in an MLOps pipeline.

## Data

CDC overwrites the file every month, so past releases are recovered from Internet Archive (Wayback Machine) captures of the CDC download URL. `wayback_index.csv` lists the 41 captures used in our analysis. The Archive's capture list changes over time, so running the collector again may select a different set.

## Run

```bash
pip install -r requirements.txt
python collect_wayback_vintages.py
python build_dataset.py --raw-dir vintages_wb --out-dir processed --wayback-index wayback_index.csv
```

- `collect_wayback_vintages.py` downloads the captures into `vintages_wb/`. The first run takes a while: the Archive often returns HTTP 503 and the script retries. It also rewrites `wayback_index.csv`; `git diff` shows whether the capture list changed.
- `build_dataset.py` cleans the captures and writes to `processed/`:

| File | Contents |
|---|---|
| `modeling_table.csv.gz` | Number of Drug Overdose Deaths, jurisdictions only (US excluded). One row per (release, jurisdiction, period) with inputs, label, label timing, and time split |
| `panel_clean.csv.gz` | All 12 indicators, cleaned |
| `vintage_catalog.csv` | One row per raw file: provenance and cleaning status |
| `qa_report.txt` | Validation checks and summary tables |

For training and evaluation, use rows with `has_label == True` and `is_label_source == False`. Data files are not committed.

## Cleaning summary

- Of the 41 captures, 37 releases are kept. Three captures have the same content as an earlier capture (the same release archived twice), and one (2019-03-31) mixes two releases in one file.
- Label: the reported count in the latest kept release, for periods through December 2024. CDC states that 2015–2024 estimates are based on final data, and these values are identical across the last three kept releases.
- The full rule set is in the docstring of `build_dataset.py`.

## First result

Releases since April 2022, jurisdictions only: the newest period is later revised up by a median of 1.78% (90th percentile 8.37%). Revisions are close to zero for periods nine or more months behind the newest.

## AI assistance

Following the course policy, we disclose that the scripts and this README were drafted with the help of Claude (Anthropic; Claude Opus 5.5 and Claude Sonnet 5.5).
