"""Study-level settings. Definitions follow ../SAP_v1.0.md; nothing here should
contradict it. Item-name / code mappings live in config_items.py."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# THE ONE SETTING TO CHANGE FOR REAL DATA: folder holding the HRS CSV exports.
# (can also be overridden with the environment variable SEPSIS_DATA_DIR)
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("SEPSIS_DATA_DIR", HERE / "synthetic_data"))

# Synthetic data are recognised by a marker file written by make_synthetic.py.
# Outputs then go to output_synthetic/ and every file is labelled.
IS_SYNTHETIC = (DATA_DIR / "_SYNTHETIC_MARKER.txt").exists()
OUT_DIR = HERE / ("output_synthetic" if IS_SYNTHETIC else "output_real")
LABEL = "SYNTHETIC DATA — NOT RESULTS"
PREFIX = "SYNTHETIC_" if IS_SYNTHETIC else ""

SEED = 20261118

# --- population (SAP 3) -----------------------------------------------------
MIN_AGE = 19                      # years at ICU admission (SAP 3, inclusion 1)
STUDY_START = "2019-01-01"        # ICU admission date, inclusive
STUDY_END = "2026-06-30"          # inclusive
ONSET_WINDOW_H = (-48, 24)        # sepsis onset relative to ICU admission
ABX_AFTER_CULTURE_H = 72          # antibiotic <= 72 h after culture
CULTURE_AFTER_ABX_H = 24          # culture <= 24 h after antibiotic
SOFA_WINDOW_H = (-48, 24)         # SOFA >= 2 window relative to onset
EARLY_EXIT_H = 24                 # death / ICU discharge within 24 h of T0
# SAP exclusion 6 says "> 6 h of outside care, where identifiable". Duration of
# outside care is not in the known HRS tables, so every identified transfer-in
# is excluded. Set False to keep them (see README, ambiguities).
EXCLUDE_ALL_TRANSFERS_IN = True
# SAP: baseline SOFA assumed 0 "unless chronic organ dysfunction is documented".
# No operational rule is given, so baseline = 0 for everyone (see README).

# --- time-zero resolution -----------------------------------------------------
# In the known headers, culture (검사) and prescription (약품) tables only carry
# calendar DATES. If no time-of-day is found, T0 is refined as:
#   onset date == hospital arrival date -> arrival date-time (내원시작일시)
#   otherwise                           -> 00:00 of the onset date
# This is a provisional rule, NOT in the SAP. See README.
T0_DATE_ONLY_FALLBACK = True

# --- baseline windows (hours relative to T0; SAP 7: "at or before T0 + 3 h") --
BASE_LAB_H = (-24, 3)
BASE_VITAL_H = (-6, 3)
LACTATE_H = (-6, 6)
SOURCE_CONTROL_H = (-6, 12)
CHEST_IMAGING_H = 48              # +/- hours around onset (date resolution)

# --- exposure (SAP 5) -----------------------------------------------------------
FLUID_CATS = (30.0, 60.0)         # <30, 30-60, >60 mL/kg per 24 h
RCS_KNOT_PCTL = (5, 35, 65, 95)   # 4 knots (Harrell's default percentiles)
CONTRAST_24H = (30.0, 60.0)       # adjusted OR for 60 vs 30 mL/kg
CONTRAST_6H = (10.0, 20.0)        # NOT specified in the SAP (see README)
PREICU_MIN_H = 3                  # completeness check: > 3 h outside ICU after T0
PREICU_UNRECORDED_MAX = 0.20      # switch T0 to ICU admission above this

# --- equivalence (SAP 8) ----------------------------------------------------------
EQUIV_MARGIN_DAYS = 2.0           # margin for Delta on VFD-28 (days)
EQUIV_MARGINS_SENS = (1.0, 3.0)   # sensitivity margins
EQUIV_MARGIN_RATIO = (0.80, 1.25)  # new invasive ventilation: ratio of effect ratios
EQUIV_MARGIN_PF = 30.0            # day-3 PaO2/FiO2, mm Hg
# Bootstrap resamples PER IMPUTATION for Delta. SAP: 2,000. The default below is
# 2,000 for real data and a small number for the synthetic test run; override
# with the environment variable SEPSIS_BOOT.
N_BOOTSTRAP = int(os.environ.get("SEPSIS_BOOT", 25 if IS_SYNTHETIC else 2000))

# --- missing data (SAP 8) -------------------------------------------------------
MAX_MISSING = 0.40
N_IMPUTATIONS = int(os.environ.get("SEPSIS_M", 20))
IMPUTER = "sklearn IterativeImputer (BayesianRidge, sample_posterior=True)"

# --- sensitivity analyses (SAP 8), toggle here ----------------------------------
SENS = {
    "t0_icu_admission": True,
    "exposure_6h": True,
    "include_covid": True,
    "exclude_ventilated_before_t0": True,
    "measured_pf_only": True,
    "ideal_body_weight": True,
    "exclude_2020_2021": True,
    "each_hospital_alone": True,
    "complete_case": True,
    "hospice_transfer_as_death": True,
}
RUN_SUBGROUPS = True
RUN_TLEARNER = True
