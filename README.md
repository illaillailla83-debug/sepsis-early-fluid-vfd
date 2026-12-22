# Early intravenous fluid volume and ventilator-free days in pulmonary and intra-abdominal sepsis: analysis code

Code of a retrospective cohort study that compares early intravenous fluid volume, and its association with
ventilator-free days to day 28, between patients with pulmonary and intra-abdominal sepsis. Two cohorts are analyzed
separately: patients admitted to the intensive care units of two hospitals of one medical center in Korea (2019 to 2026),
and MIMIC-IV v3.1.

No data are in this repository. The hospital data cannot be shared publicly under the regulations of the institution and
the conditions of ethical approval. MIMIC-IV is available from PhysioNet to credentialed users
(https://physionet.org/content/mimiciv/3.1/).

## Software

- Python 3.12.10 with the packages of `requirements.txt` (`python -m pip install -r requirements.txt`)
- R 4.6.2 with grf 2.6.1 (causal forests only)

Scripts are run as `python -P -X utf8 analysis/<script> [arguments]`. They read the exports of the hospital research data
platform from `data_raw/` beside `analysis/`, and write patient-level intermediate files to `data_derived/`, aggregate result
tables to `tables/` and figures to `figures/`. The scripts print and save aggregate results only; patient-level files stay in
`data_derived/` and in the local MIMIC-IV folder.

This copy differs from the working scripts only in comments and in the lines that hold local folders, which are placeholders
here:

| Script | Variable | Meaning |
|---|---|---|
| `00_stage4_merge_lab.py` | `LAB` | folder with the laboratory exports |
| `20_mimic_extract.py`, `21_mimic_cohort.py`, `23_manuscript_tables_figures.py` | `SRC`, `MIMIC_SRC` | folder with the MIMIC-IV v3.1 files (`hosp/`, `icu/`) |
| `20_mimic_extract.py`, `21_mimic_cohort.py`, `22_mimic_analysis.py`, `25_causal_forest.py`, `26_causal_forest_tables_figures.py` | `OUT`, `MIMIC` | local folder for the patient-level files derived from MIMIC-IV |
| `25_causal_forest.py` | `RSCRIPT` | the `Rscript` executable |

## Scripts

| Script | What it does | Result files |
|---|---|---|
| `00_stage1_icu_list.py`, `00_stage2_narrow.py` | Patients with an ICU stay in the study period; screening by diagnosis codes | summaries in `data_derived/` |
| `00_stage3_check_base.py`, `00_stage3_check_series.py` | Integrity checks of the exports | summaries in `data_derived/` |
| `00_stage3_t0_fluid.py` | Suspected infection and time zero; fluid volume from orders | `cohort_t0_fluid.pkl` |
| `00_stage3_extract_obs.py`, `00_stage3_vfd_weight.py` | Body weight, respiratory support, ventilator-free days | `obs_resp_weight.pkl`, `cohort_prelim.pkl` |
| `00_stage3_extract_io.py`, `00_stage3_exposure_charted.py` | Charted intravenous intake (primary exposure) | `obs_io_all.pkl`, `cohort_prelim.pkl`, `stage3_exposure_charted_summary.txt` |
| `00_stage4_merge_lab.py`, `00_stage4_extract_obs_sofa.py`, `00_stage4_sofa_sepsis3.py` | Laboratory values, SOFA score, Sepsis-3 criterion | `lab_key.pkl`, `obs_sofa.pkl`, `cohort_sofa.pkl` |
| `00_stage5_source_exclusions.py` | Source of infection and exclusions | `cohort_stage5.pkl` |
| `00_stage6_extract_vitals.py`, `00_stage6_covariates_table1.py` | Covariates; analysis file | `obs_vitals.pkl`, `analysis_baseline.pkl` |
| `00_stage7_tables_figures.py` | Baseline table, missing data, size of the cohort under alternative definitions | `table1_baseline.csv`, `tableS1_missing_data_pct.csv`, `tableS2_alternative_definitions.csv` |
| `10_primary_analysis.py 100 20` | Hospital cohort: multiple imputation, comparison of practice between sources, primary model, secondary outcomes, subgroups, sensitivity analyses, overlap weighting, bootstrap (100 resamples in each of 20 imputed data sets) | `results_*.csv` |
| `20_mimic_extract.py`, `21_mimic_cohort.py <microbiologyevents.csv.gz>` | MIMIC-IV: candidate stays; cohort, exposure, outcome, covariates | `mimic_analysis.pkl` (local MIMIC-IV folder) |
| `22_mimic_analysis.py 100 20 mimic_` | MIMIC-IV: the analyses of script 10 | `mimic_results_*.csv` |
| `24_hospital_icu_anchor_display.py 100 20` | Hospital cohort with volume counted from ICU admission (post hoc displays) | `posthoc_icuanchor_*.csv` |
| `23_manuscript_tables_figures.py` | Crude descriptive tables, flow of patients, and the figures | `ms_*.csv`, Figures 1 to 4, Supplementary Figures 1 to 4 |
| `25_causal_forest.py hospital`, `25_causal_forest.py mimic`, `25_causal_forest.R` | Exploratory causal forests: one forest in each imputed data set, pooled with Rubin's rules | `cf_<version>_*.csv` |
| `26_causal_forest_tables_figures.py` | Tables and figure of the causal forests | `cf_ms_*.csv`, Supplementary Figure 5 |
| `27_subgroup_sizes.py` | Sizes of the hospital and age subgroups, cross-tabulated | `ms_subgroup_sizes_hospital_by_age.csv` |
| `28_check_proportional_odds.py` | Proportional-odds code compared with statsmodels on simulated data (reads no patient data) | `ms_proportional_odds_check.csv` |
| `common.py` | Proportional-odds model with robust covariance, restricted cubic spline, Rubin's rules, Wald test after multiple imputation, reading of the equivalence interval, E-value | |
| `config.py` | Imported by `common.py`. None of its settings is used by the functions that the scripts above call; it belongs to an earlier framework that was run on simulated data only and is not part of this repository | |

Order of a full run: `00_stage1`, `00_stage2`, `00_stage3` (`check_base`, `check_series`, `t0_fluid`, `extract_obs`,
`vfd_weight`, `extract_io`, `exposure_charted`), `00_stage4` (`merge_lab`, `extract_obs_sofa`, `sofa_sepsis3`), `00_stage5`,
`00_stage6` (`extract_vitals`, `covariates_table1`), `00_stage7`, `10`, `24`, `20`, `21`, `22`, `23`, `25 hospital`,
`25 mimic`, `26`, `27`, `28`.

## Tables and figures of the article

| Table or figure | Main scripts |
|---|---|
| Table 1 | `00_stage7_tables_figures.py` |
| Table 2, Supplementary Table 7 | `10`, `22`, `24` (comparison between sources), `23` (crude volumes) |
| Tables 3 and 4 | `10`, `22`, `24` (models and equivalence), `23` (crude outcomes) |
| Figures 1 to 4, Supplementary Figures 1 to 4 | `23` |
| Supplementary Table 2 | definitions and code lists in `00_stage3_*` to `00_stage6_*`, `20`, `21` |
| Supplementary Table 4 | `23` |
| Supplementary Tables 5 and 6 | `00_stage7_tables_figures.py` |
| Supplementary Tables 3 and 8 to 12 | `10`, `22` |
| Supplementary Tables 13 to 15, Supplementary Figure 5 | `25`, `26` |
| Sizes of subgroups in the notes of Supplementary Tables 10 and 14 | `27` |
| Check of the proportional-odds code in Supplementary Table 3 | `28` |
| Counts quoted in Supplementary Table 1 | `00_stage3_exposure_charted.py`, `23` |

"SAP" in the comments is the statistical analysis plan of the study. Its amendments and the deviations from it are listed in
Supplementary Table 1 of the article.
