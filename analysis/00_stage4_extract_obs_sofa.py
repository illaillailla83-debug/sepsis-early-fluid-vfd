"""Stage 4: pull the clinical-observation items needed for SOFA (blood pressure, SpO2, FiO2, GCS, vasoactive drugs).

Reads the two large 임상관찰 exports in chunks, keyed by the base-bundle patient id (linked through 내원식별자).
Writes data_derived/obs_sofa.pkl (patient-level, local only). Prints aggregates only.
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
SRC = {1: ("1794", "1783"), 2: ("1798", "1784")}
ITEMS = {"SBP", "DBP", "MBP", "ART_SBP", "ART_DBP", "ART_MBP", "ABP_SBP", "ABP_DBP", "ABP_MBP", "SpO2", "FIO2",
         "Eye Opening Response", "Verbal Response", "Motor Response",
         "Norepinephrine", "Vasopressin", "Epinephrine", "Dopamine", "Dobutamine"}
COLS = ["내원식별자", "측정일시", "항목명", "임상관찰분류", "측정값(텍스트)", "측정값(숫자)"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parts = []
    for part, (dt, base) in SRC.items():
        v = pd.read_csv(glob.glob(str(RAW / f"dt_{base}_내원_*.csv"))[0], dtype=str, encoding="utf-8-sig", usecols=["환자식별자", "내원식별자"])
        vmap = v.drop_duplicates("내원식별자").set_index("내원식별자")["환자식별자"]
        f = glob.glob(str(RAW / f"dt_{dt}_임상관찰_*.csv"))[0]
        for ch in pd.read_csv(f, dtype=str, encoding="utf-8-sig", usecols=COLS, chunksize=2_000_000):
            ch = ch[ch["항목명"].isin(ITEMS)].copy()
            ch["pid"] = ch["내원식별자"].map(vmap)
            ch = ch.dropna(subset=["pid"])
            ch["t"] = pd.to_datetime(ch["측정일시"], errors="coerce")
            ch["v"] = pd.to_numeric(ch["측정값(숫자)"], errors="coerce")
            parts.append(ch[["pid", "t", "항목명", "임상관찰분류", "v", "측정값(텍스트)"]])
        print(f"part {part} done", flush=True)
    d = pd.concat(parts, ignore_index=True)
    for c in ("항목명", "임상관찰분류"):
        d[c] = d[c].astype("category")
    d.to_pickle(OUT / "obs_sofa.pkl")
    g = d.groupby(["임상관찰분류", "항목명"], observed=True).agg(rows=("v", "size"), numeric=("v", "count"), pts=("pid", "nunique"),
                                                          p01=("v", lambda s: s.quantile(.01)), p50=("v", "median"), p99=("v", lambda s: s.quantile(.99)))
    print(g.to_string())
    for it in ("Verbal Response", "Eye Opening Response", "Motor Response"):
        x = d[d["항목명"] == it]
        print(it, "text values:", x["측정값(텍스트)"].value_counts(dropna=False).head(15).to_dict())
        print(it, "numeric values:", x["v"].value_counts(dropna=False).sort_index().to_dict())
    fi = d[d["항목명"] == "FIO2"]
    print("FIO2 by category:", fi.groupby("임상관찰분류", observed=True)["v"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
