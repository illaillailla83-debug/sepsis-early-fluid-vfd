"""Stage 1: from the ICU-admission export (all adult inpatients), list the patients who had an ICU stay in the study period.

Input : ../data_raw/dt_*_중환자실 내원기록_*.csv   (HRS export, one row per ICU stay segment)
Output: ../data_derived/stage1_icu_patient_ids.csv (one pseudonymised patient id per row, for upload to HRS as the stage-2 cohort)
        ../data_derived/stage1_summary.txt          (aggregate counts only)
Prints aggregates only; never prints patient rows.
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
OUT.mkdir(exist_ok=True)
files = sorted(glob.glob(str(RAW / "dt_*중환자실*.csv")))
assert len(files) == 1, files
f = Path(files[0])
df = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
n_name = int(f.stem.split("_")[-1])
lines = [f"file: {f.name}", f"rows: {len(df):,} (file name says {n_name:,}; match={len(df) == n_name})", f"columns: {list(df.columns)}"]

start = pd.to_datetime(df["시작일시"], errors="coerce")
end = pd.to_datetime(df["종료일시"], errors="coerce")
df["start"], df["end"] = start, end
lines.append(f"start missing: {start.isna().sum():,}; end missing: {end.isna().sum():,}")
lines.append(f"start range: {start.min()} ~ {start.max()}")
los_h = (end - start).dt.total_seconds() / 3600
lines.append("segment length (h) quantiles: " + ", ".join(f"{q:.0%}={los_h.quantile(q):.1f}" for q in (0.05, 0.25, 0.5, 0.75, 0.95)))
lines.append(f"unique patients: {df['환자식별자'].nunique():,}; unique encounters: {df['내원식별자'].nunique():,}")
for col in ("의료기관", "병실정보(중환자실구분정보)", "퇴실결과구분", "중환자실등록순번", "이전병실정보"):
    if col in df.columns:
        vc = df[col].value_counts(dropna=False).head(25)
        lines.append(f"\n[{col}]\n" + vc.to_string())
if "담당진료과" in df.columns:
    lines.append("\n[담당진료과 top 25]\n" + df["담당진료과"].value_counts().head(25).to_string())
lines.append("\n[ICU segments by start year x hospital]\n" + pd.crosstab(start.dt.year, df["의료기관"]).to_string())

in_period = (start >= "2019-01-01") & (start < "2026-07-01")
ids = df.loc[in_period, "환자식별자"].dropna().drop_duplicates().sort_values()
lines.append(f"\npatients with an ICU segment starting 2019-01-01..2026-06-30: {len(ids):,}")
ids.to_frame("환자식별자").to_csv(OUT / "stage1_icu_patient_ids.csv", index=False, encoding="utf-8-sig")
(OUT / "stage1_summary.txt").write_text("\n".join(lines), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(lines))
