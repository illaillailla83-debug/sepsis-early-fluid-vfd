"""Stage 6: baseline covariates (SAP section 7) for the eligible cohort and a baseline table by infection source.

No outcome and no exposure variable is tabulated here (SAP Amendment 3, item 9: chart validation of source comes first).
Definitions
  age, sex             patient tab; age at ICU admission
  height, BMI          charted height closest to T0; BMI = weight / height^2 (charted BMI when height is missing)
  admission route      OR = any operating-room procedure starting within 24 h before ICU admission; ED = ICU admission within
                       24 h of hospital admission through the emergency department; otherwise ward
  comorbidity          Charlson components from KCD codes registered up to the index discharge (ICD-10 coding of Quan et al.,
                       Med Care 2005 - mapping written from memory, to be checked against the paper before submission)
  vital signs          highest heart rate, respiratory rate and temperature from T0-6 h to T0+3 h
  laboratory           last value from T0-24 h to T0+3 h
  antibiotic delay     first systemic antibiotic minus T0 (h)
  source control       abdominal operation starting from T0-12 h to T0+12 h; surgery within 24 h = any operation T0+-24 h
  blood products       sum of pack volumes with transfusion start T0..T0+24 h (returned/discarded packs excluded)
Outputs: data_derived/analysis_baseline.pkl (patient-level, local only); tables/table1_baseline_by_source.csv and
data_derived/stage6_covariates_summary.txt (aggregates only).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, TAB = ROOT / "data_raw", ROOT / "data_derived", ROOT / "tables"
ABD_OP = (r"lapar|cholecystectomy|append|hartmann|colectomy|anterior resection|gastrectomy|omentopexy|ileostomy|colostomy|cecectomy|"
          r"bowel|intestin|adhesiolysis|pancrea|hepatectomy|sectionectomy|bile duct|choledoch|hepaticojejun|splenectomy|gastrojejun|"
          r"whipple|peritone|primary closure|enterectomy|segmentectomy of liver|drainage of (?:liver|intra|abdom|pelvi)")
CH = {  # Quan 2005 ICD-10 prefixes (dots removed)
    "mi": (1, "I21|I22|I252"), "chf": (1, "I099|I110|I130|I132|I255|I420|I42[5-9]|I43|I50|P290"),
    "pvd": (1, "I70|I71|I731|I738|I739|I771|I790|I792|K551|K558|K559|Z958|Z959"), "cvd": (1, "G45|G46|H340|I6"),
    "dementia": (1, "F0[0-3]|F051|G30|G311"), "cpd": (1, "I278|I279|J4[0-7]|J6[0-7]|J684|J701|J703"),
    "rheum": (1, "M05|M06|M315|M3[2-4]|M351|M353|M360"), "pud": (1, "K2[5-8]"),
    "liver_mild": (1, "B18|K70[0-3]|K709|K71[3-5]|K717|K73|K74|K760|K76[2-4]|K768|K769|Z944"),
    "dm": (1, "E1[0-4][01689]"), "dm_cc": (2, "E1[0-4][2-57]"), "hemiplegia": (2, "G041|G114|G801|G802|G81|G82|G83[0-49]"),
    "renal": (2, "I120|I131|N03[2-7]|N05[2-7]|N18|N19|N250|Z49[0-2]|Z940|Z992"),
    "cancer": (2, "C[01]|C2[0-6]|C3[0-4]|C3[7-9]|C4[01]|C43|C4[5-9]|C5[0-8]|C6|C7[0-6]|C8[1-5]|C88|C9[0-7]"),
    "liver_severe": (3, "I850|I859|I864|I982|K704|K711|K721|K729|K76[5-7]"), "metastatic": (6, "C77|C78|C79|C80"), "aids": (6, "B2[0-24]")}
L = []


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def rd(tab, cols, bundles=("1783", "1784")):
    return pd.concat([pd.read_csv(glob.glob(str(RAW / f"dt_{b}_{tab}_*.csv"))[0], dtype=str, encoding="utf-8-sig", usecols=cols) for b in bundles]).rename(columns={"환자식별자": "pid"})


def rel(frame, t0):
    frame = frame[frame["pid"].isin(t0.index)].copy()
    frame["h"] = (frame["t"] - frame["pid"].map(t0)).dt.total_seconds() / 3600
    return frame


def smd(x, g):
    a, b = x[g].astype(float), x[~g].astype(float)
    s = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else np.nan


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    TAB.mkdir(exist_ok=True)
    d = pd.read_pickle(OUT / "cohort_stage5.pkl").set_index("pid")
    d = d[d["eligible"]].copy()
    t0 = d["t0"]
    s = pd.read_pickle(OUT / "cohort_sofa.pkl").set_index("pid")
    d = d.join(s[["s_resp", "s_coag", "s_liver", "s_cv", "s_cns", "s_renal", "pf_min", "mbp_min", "gcs_min", "lactate_t0", "norepi_dose", "norepi_any"]])
    say(f"eligible cohort: {len(d):,}")

    pt = rd("환자", ["환자식별자", "생년월일", "성별"]).drop_duplicates("pid").set_index("pid")
    d["age"] = (d["icu_in"] - pd.to_datetime(pt["생년월일"].reindex(d.index), errors="coerce")).dt.days / 365.25
    d["male"] = (pt["성별"].reindex(d.index) == "M").astype(float)

    o = pd.read_pickle(OUT / "obs_resp_weight.pkl")
    for item, col, lo, hi in (("키", "height", 120, 210), ("BMI", "bmi_charted", 10, 70)):
        x = rel(o[(o["항목명"] == item) & o["v"].between(lo, hi)][["pid", "t", "v"]], t0)
        d[col] = x.sort_values("h", key=abs).drop_duplicates("pid").set_index("pid")["v"]
    d["bmi"] = (d["weight"] / (d["height"] / 100) ** 2).where(lambda b: b.between(10, 70)).fillna(d["bmi_charted"].where(d["weight"].notna()))

    op = rd("수술_시술", ["환자식별자", "수술/시술 시작일시", "수술/시술명"])
    op["t"] = pd.to_datetime(op["수술/시술 시작일시"], errors="coerce")
    op = rel(op.dropna(subset=["t"]), t0)
    op["h_icu"] = (op["pid"].map(d["icu_in"]) - op["t"]).dt.total_seconds() / 3600
    op["abd"] = op["수술/시술명"].str.contains(ABD_OP, case=False, na=False) & ~op["수술/시술명"].str.contains("ventriculoperitoneal", case=False, na=False)
    from_or = d.index.isin(op.loc[op["h_icu"].between(0, 24), "pid"])
    v = rd("내원", ["환자식별자", "내원식별자", "내원최초도착경로"]).drop_duplicates("내원식별자").set_index("내원식별자")
    via_ed = d["visit"].map(v["내원최초도착경로"]).fillna("").str.contains("응급")
    early = (d["icu_in"] - d["adm_in"]).dt.total_seconds() / 3600 <= 24
    d["route"] = np.where(from_or, "OR", np.where(via_ed & early, "ED", "ward"))
    d["source_control_12h"] = d.index.isin(op.loc[op["abd"] & op["h"].between(-12, 12), "pid"])
    d["surgery_24h"] = d.index.isin(op.loc[op["h"].between(-24, 24), "pid"])

    dx = rd("진단", ["환자식별자", "진단등록일자", "KCD9 진단코드"])
    dx = dx[dx["pid"].isin(d.index)].copy()
    dx["reg"] = pd.to_datetime(dx["진단등록일자"], errors="coerce")
    lim = dx["pid"].map(d["adm_out"])
    dx = dx[dx["reg"].isna() | lim.isna() | (dx["reg"] <= lim)]
    k = dx["KCD9 진단코드"].fillna("").str.replace(".", "", regex=False)
    for name, (w, pat) in CH.items():
        d["cc_" + name] = d.index.isin(dx.loc[k.str.contains("^(?:" + pat + ")"), "pid"])
    d.loc[d["cc_dm_cc"], "cc_dm"] = False
    d.loc[d["cc_liver_severe"], "cc_liver_mild"] = False
    d.loc[d["cc_metastatic"], "cc_cancer"] = False
    d["charlson"] = sum(d["cc_" + n].astype(int) * w for n, (w, _) in CH.items())

    vt = rel(pd.read_pickle(OUT / "obs_vitals.pkl"), t0)
    vt = vt[vt["h"].between(-6, 3)]
    for item, col, lo, hi in (("PR", "hr_max", 20, 250), ("RR", "rr_max", 4, 80), ("BT", "temp_max", 30, 43)):
        d[col] = vt[(vt["항목명"] == item) & vt["v"].between(lo, hi)].groupby("pid")["v"].max()

    lab = rel(pd.read_pickle(OUT / "lab_key.pkl"), t0)
    lab = lab[lab["h"].between(-24, 3)].sort_values("h")
    for a in ("creatinine", "bilirubin", "platelet", "albumin", "hb", "wbc", "crp"):
        d[a] = lab[lab["analyte"] == a].drop_duplicates("pid", keep="last").set_index("pid")["v"]

    d["abx_delay_h"] = (d["t0_abx"] - d["t0"]).dt.total_seconds() / 3600
    # the 1781/1782 bundles carry their own patient ids: link through the visit id
    tr = rd("수혈", ["내원식별자", "수혈시작일시", "혈액팩용량", "반납폐기구분코드"], bundles=("1781", "1782"))
    tr["pid"] = tr["내원식별자"].map(v["pid"])
    tr = tr[~tr["반납폐기구분코드"].isin(["P", "A"]) & tr["pid"].notna()]
    tr["t"] = pd.to_datetime(tr["수혈시작일시"], errors="coerce")
    tr["ml"] = pd.to_numeric(tr["혈액팩용량"], errors="coerce")
    tr = rel(tr.dropna(subset=["t"]), t0)
    d["blood_ml_24h"] = tr[tr["h"].between(0, 24)].groupby("pid")["ml"].sum().reindex(d.index).fillna(0)
    d["blood_any_24h"] = d["blood_ml_24h"] > 0
    d["hospital_seoul"] = d["hospital"] == "서울병원"
    for r in ("none", "low-flow", "HFNC", "NIV", "invasive"):
        pass
    say("respiratory support at T0: " + str(d["resp_t0"].value_counts(dropna=False).to_dict()))
    say("admission route: " + str(d["route"].value_counts().to_dict()))

    cont = ["age", "weight", "bmi", "charlson", "sofa_max", "s_resp", "s_coag", "s_liver", "s_cv", "s_cns", "s_renal", "lactate_t0", "mbp_min", "norepi_dose",
            "hr_max", "rr_max", "temp_max", "pf_min", "gcs_min", "creatinine", "bilirubin", "platelet", "albumin", "hb", "wbc", "crp", "abx_delay_h", "blood_ml_24h"]
    cat = ["male", "hospital_seoul", "cc_chf", "cc_cpd", "cc_renal", "cc_liver_mild", "cc_liver_severe", "cc_cancer", "cc_metastatic", "cc_dm", "cc_dm_cc", "cc_cvd", "cc_mi",
           "ckd", "cirrhosis", "vaso_any", "shock", "er_transfer_in", "early_icu_discharge", "surgery_24h", "source_control_12h", "blood_any_24h", "abd_op", "elective_op_before"]
    for lev in d["route"].unique():
        d["route_" + lev] = d["route"] == lev
        cat.append("route_" + lev)
    for lev in d["resp_t0"].dropna().unique():
        d["resp_" + str(lev)] = d["resp_t0"] == lev
        cat.append("resp_" + str(lev))
    for y in sorted(d["yr"].unique()):
        d[f"yr_{y}"] = d["yr"] == y
        cat.append(f"yr_{y}")
    g = d["source"] == "pulmonary"
    rows = [dict(variable="n", pulmonary=f"{int(g.sum()):,}", abdominal=f"{int((~g).sum()):,}", smd="", missing_pct="")]
    for c in cont:
        f = lambda x: f"{x.median():.1f} ({x.quantile(.25):.1f}-{x.quantile(.75):.1f})"
        rows.append(dict(variable=c, pulmonary=f(d.loc[g, c]), abdominal=f(d.loc[~g, c]), smd=f"{smd(d[c], g):.2f}", missing_pct=f"{d[c].isna().mean() * 100:.1f}"))
    for c in cat:
        x = d[c].astype(float)
        f = lambda z: f"{int(z.sum()):,} ({z.mean() * 100:.1f})"
        rows.append(dict(variable=c, pulmonary=f(x[g]), abdominal=f(x[~g]), smd=f"{smd(x, g):.2f}", missing_pct=f"{d[c].isna().mean() * 100:.1f}"))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "table1_baseline_by_source.csv", index=False, encoding="utf-8-sig")
    say("\nBaseline characteristics by source: median (IQR) or n (%); SMD = pulmonary minus abdominal")
    say(t.to_string(index=False))
    over40 = [c for c in cont + cat if d[c].isna().mean() > 0.4]
    say(f"\ncovariates missing in > 40 % (SAP: not used as covariates): {over40}")
    d.reset_index().to_pickle(OUT / "analysis_baseline.pkl")
    (OUT / "stage6_covariates_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
