"""Sizes of the hospital and age subgroups of the hospital cohort, cross-tabulated.

The two hospitals and the two age groups (75 years or older; younger than 75) have the same numbers of patients. This script
writes the 2 x 2 table that shows they are different patients; the supplement quotes it in the notes of Supplementary Tables
10 and 14.

Usage: python -P -X utf8 analysis/27_subgroup_sizes.py
Input: data_derived/analysis_baseline.pkl.  Output (four counts): tables/ms_subgroup_sizes_hospital_by_age.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, TAB = ROOT / "data_derived", ROOT / "tables"


def main():
    d = pd.read_pickle(OUT / "analysis_baseline.pkl")
    hosp = d["hospital"].map({"목동병원": "Mokdong", "서울병원": "Seoul"})
    assert hosp.notna().all() and d["age"].notna().all()
    age = (d["age"] >= 75).map({True: "75 or older", False: "younger than 75"})
    t = pd.crosstab(hosp, age).stack().rename("n").reset_index()
    t.columns = ["hospital", "age", "n"]
    assert len(t) == 4 and t["n"].sum() == len(d) and t["n"].min() >= 10          # aggregate counts only, no small cell
    t.to_csv(TAB / "ms_subgroup_sizes_hospital_by_age.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
