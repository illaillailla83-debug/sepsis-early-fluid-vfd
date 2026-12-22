"""Stage 4: merge the 90 laboratory exports (100-patient batches, DT1829-DT1918) and keep the analytes needed for
SOFA and baseline covariates.

Input : <folder of the laboratory exports>/dt_*_검사_*.csv  (duplicate downloads named "... (1).csv" are skipped)
Linking: 내원식별자 -> base-bundle patient id (내원 tab of DT1783/DT1784). Rows whose visit is not in the base bundle are
         linked through the export's own patient id when that id maps to exactly one base patient.
Time   : 결과등록일시 (result registration time; 접수일자/시행일자 carry no clock time). 시행일자 is used to cut the window.
Window : 시행일자 within index date -3 .. +28 days (the HRS period filter acts on the order date, so a few rows fall outside).
Units  : lactate reported in mg/dL is converted to mmol/L (/9.01).
Output : data_derived/lab_key.pkl (patient-level, local only) and data_derived/stage4_lab_summary.txt (aggregates only).
"""
import glob
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
LAB = Path("path/to/laboratory_exports")
KEY = {"creatinine": ["L3041"], "bilirubin": ["L3011"], "platelet": ["L2009"], "albumin": ["L3010"],
       "hb": ["L2003"], "wbc": ["L2001"], "lactate": ["L84288", "L8170", "L84458", "L84308"],
       "pao2": ["L84283", "L84013", "L84303", "L81103"], "fio2": ["L84289", "L84459"],
       "crp": ["L3092", "L79405", "L5102", "L30921"]}
CODE2A = {c: a for a, cs in KEY.items() for c in cs}
L = []


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    v = pd.concat([pd.read_csv(glob.glob(str(RAW / f"dt_{b}_내원_*.csv"))[0], dtype=str, encoding="utf-8-sig", usecols=["환자식별자", "내원식별자"]) for b in ("1783", "1784")])
    vmap = v.drop_duplicates("내원식별자").set_index("내원식별자")["환자식별자"]
    files = sorted(f for f in glob.glob(str(LAB / "dt_*_검사_*.csv")) if not re.search(r"\(\d+\)\.csv$", f))
    say(f"files: {len(files)}")
    keep, other = [], {}
    n_all = n_out = n_unlinked = n_rescued = 0
    for f in files:
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
        n_all += len(d)
        d["pid"] = d["내원식별자"].map(vmap)
        one = d.dropna(subset=["pid"]).groupby("환자식별자")["pid"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else None)
        miss = d["pid"].isna()
        d.loc[miss, "pid"] = d.loc[miss, "환자식별자"].map(one)
        n_rescued += int(miss.sum() - d["pid"].isna().sum())
        n_unlinked += int(d["pid"].isna().sum())
        off = (pd.to_datetime(d["시행일자"], errors="coerce") - pd.to_datetime(d["기준시점"], errors="coerce")).dt.days
        out = ~off.between(-3, 28)
        n_out += int(out.sum())
        d = d[~out & d["pid"].notna()]
        k = d["검사코드"].isin(CODE2A)
        for (c, nm), n in d.loc[~k].groupby(["검사코드", "검사명"]).size().items():
            other[(c, nm)] = other.get((c, nm), 0) + n
        d = d[k].copy()
        d["analyte"] = d["검사코드"].map(CODE2A)
        d["t"] = pd.to_datetime(d["결과등록일시"].str.slice(0, 19), errors="coerce")
        d["day"] = pd.to_datetime(d["시행일자"], errors="coerce")
        d["v"] = pd.to_numeric(d["검사결과(숫자)"], errors="coerce")
        keep.append(d[["pid", "analyte", "검사코드", "검사명", "t", "day", "v", "검사결과(문자)", "기준단위"]])
    d = pd.concat(keep, ignore_index=True)
    say(f"rows read: {n_all:,}; outside -3..+28 d by 시행일자: {n_out:,}; not linkable to a base patient: {n_unlinked:,} (rescued through export patient id: {n_rescued:,})")
    say(f"key-analyte rows kept: {len(d):,}; patients: {d['pid'].nunique():,}")
    say(f"result time missing: {d['t'].isna().sum():,}; time without clock (00:00:00): {(d['t'].dt.strftime('%H:%M:%S') == '00:00:00').mean():.3f}")
    lag = (d["t"] - d["day"]).dt.total_seconds() / 3600
    say(f"result registration minus 시행일자 00:00 (h): median {lag.median():.1f}, p01 {lag.quantile(.01):.1f}, p99 {lag.quantile(.99):.1f}; >48 h: {(lag > 48).mean():.4f}; <0: {(lag < 0).mean():.4f}")
    say("\nby analyte / code / unit (numeric share, p01, median, p99):")
    g = d.groupby(["analyte", "검사코드", "검사명", "기준단위"], dropna=False).agg(rows=("v", "size"), numeric=("v", "count"), pts=("pid", "nunique"),
        p01=("v", lambda s: s.quantile(.01)), p50=("v", "median"), p99=("v", lambda s: s.quantile(.99)))
    say(g.round(2).to_string())
    nn = d[d["v"].isna()]
    say("\nnon-numeric result text (top 8 per analyte):")
    for a, x in nn.groupby("analyte"):
        say(f"  {a}: {x['검사결과(문자)'].value_counts(dropna=False).head(8).to_dict()}")
    # censored results ("<0.14", "> 40.00") take the reported limit, so that extreme values are not lost
    cens = pd.to_numeric(d["검사결과(문자)"].str.extract(r"^\s*[<>]\s*([0-9.]+)\s*$")[0], errors="coerce")
    fill = d["v"].isna() & cens.notna()
    d.loc[fill, "v"] = cens[fill]
    say(f"\ncensored results set to the reported limit: {int(fill.sum()):,} rows; by analyte: {d.loc[fill, 'analyte'].value_counts().to_dict()}")
    # unit harmonisation
    mg = (d["analyte"] == "lactate") & d["기준단위"].fillna("").str.contains("mg", case=False)
    d.loc[mg, "v"] = d.loc[mg, "v"] / 9.01
    say(f"\nlactate rows converted mg/dL -> mmol/L: {int(mg.sum()):,}; lactate after conversion: median {d.loc[d['analyte'] == 'lactate', 'v'].median():.2f}, p99 {d.loc[d['analyte'] == 'lactate', 'v'].quantile(.99):.2f}")
    d = d.dropna(subset=["v", "t"])
    d["analyte"] = d["analyte"].astype("category")
    d[["pid", "analyte", "검사코드", "t", "day", "v"]].to_pickle(OUT / "lab_key.pkl")
    say(f"saved lab_key.pkl rows: {len(d):,}")
    say("patients with at least one value, by analyte: " + str(d.groupby("analyte", observed=True)["pid"].nunique().to_dict()))
    top = sorted(other.items(), key=lambda x: -x[1])[:60]
    say("\nother codes present (top 60 by rows; not kept): " + "; ".join(f"{c} {nm} {n:,}" for (c, nm), n in top))
    (OUT / "stage4_lab_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
