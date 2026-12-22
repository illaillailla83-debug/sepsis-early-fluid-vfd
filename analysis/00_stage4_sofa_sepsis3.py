"""Stage 4: SOFA components in the window T0-48 h .. T0+24 h and the Sepsis-3 criterion (SAP section 3).

Inputs (data_derived): cohort_prelim.pkl, lab_key.pkl, obs_sofa.pkl, obs_resp_weight.pkl; raw 약품/간호수행/진단 tabs.
Worst value of each component inside the window is scored (Vincent 1996 thresholds).

Operational choices (none is tuned on outcome data):
  resp   PaO2 (arterial codes) / FiO2. FiO2 = analyser-entered FiO2 on the same result (RP500 arterial), else the nearest
         charted FIO2 within +-2 h. Scores 3-4 require a ventilator-category or high-flow record within +-12 h, else capped
         at 2. No PaO2/FiO2 pair -> component not assessable (counts 0 toward the criterion, reported as missing).
  coag   lowest platelet.  liver  highest total bilirubin.  renal  highest creatinine (urine output not used).
  cv     MBP < 70 -> 1; dobutamine or dopamine (dose <= 5 or unknown) -> 2; dopamine > 5, norepinephrine/epinephrine
         (dose <= 0.1 or unknown) or vasopressin -> 3; dopamine > 15 or norepinephrine/epinephrine > 0.1 ug/kg/min -> 4.
         Drug use = nurse-recorded administration (ATC C01CA03/04/07/24, H01BA01) or a charted dose > 0 in the window.
  cns    lowest GCS. Verbal score not testable (endotracheal/tracheostomy) is estimated from eye and motor scores
         (regression of Rutledge et al., J Trauma 1996, doi 10.1097/00005373-199609000-00022: V = -0.3756 + 0.5713*M
         + 0.4233*E; validated in non-intubated trauma patients by Meredith et al., J Trauma 1998;44:839-45; coefficients
         checked against secondary sources only, full text not yet seen); sensitivity version drops the CNS component.
  baseline  primary (SAP): 0 unless chronic organ dysfunction is documented -> renal points do not count when CKD (N18)
         is coded up to the index ICU stay, hepatic points do not count when cirrhosis is coded. Alternative: baseline 0
         for everybody.
Outputs: data_derived/cohort_sofa.pkl (patient-level, local only), stage4_sofa_summary.txt (aggregates only).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
SRC = {1: dict(base="1783", drug="1792", nurse="1795"), 2: dict(base="1784", drug="1796", nurse="1799")}
VASO_ATC = {"C01CA03": "norepi", "C01CA24": "epi", "C01CA04": "dopa", "C01CA07": "dobu", "H01BA01": "vp"}
OBS_DRUG = {"Norepinephrine": "norepi", "Epinephrine": "epi", "Dopamine": "dopa", "Dobutamine": "dobu", "Vasopressin": "vp"}
ART_PAO2 = {"L84283", "L84013", "L84303", "L81103"}
CIRRH = r"^(?:K703|K717|K721|K74|K766|I85)"
L = []


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def rd(dt, tab, cols):
    return pd.read_csv(glob.glob(str(RAW / f"dt_{dt}_{tab}_*.csv"))[0], dtype=str, encoding="utf-8-sig", usecols=cols)


def in_window(d, t0, lo=-48, hi=24):
    d = d[d["pid"].isin(t0.index)].copy()
    d["h"] = (d["t"] - d["pid"].map(t0)).dt.total_seconds() / 3600
    return d[d["h"].between(lo, hi)]


def cut(s, edges, right=False):
    """score 0..4 from ascending edges; NaN stays NaN"""
    out = pd.Series(np.searchsorted(edges, s.to_numpy(), side="right" if not right else "left"), index=s.index, dtype="float")
    return out.where(s.notna())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    c = pd.read_pickle(OUT / "cohort_prelim.pkl")
    coh = c[c["t0"].notna()].set_index("pid")
    t0 = coh["t0"]
    say(f"T0 candidates: {len(coh):,}  by hospital: {coh['hospital'].value_counts().to_dict()}")
    res = pd.DataFrame(index=coh.index)

    # ---------- laboratory components
    lab = in_window(pd.read_pickle(OUT / "lab_key.pkl"), t0)
    for a, how in (("platelet", "min"), ("bilirubin", "max"), ("creatinine", "max")):
        res[a] = lab[lab["analyte"] == a].groupby("pid")["v"].agg(how)
    res["s_coag"] = 4 - cut(res["platelet"], [20, 50, 100, 150])
    res["s_liver"] = cut(res["bilirubin"], [1.2, 2.0, 6.0, 12.0])
    res["s_renal"] = cut(res["creatinine"], [1.2, 2.0, 3.5, 5.0])

    # ---------- respiratory
    pa = lab[(lab["analyte"] == "pao2") & lab["검사코드"].isin(ART_PAO2) & lab["v"].between(20, 700)][["pid", "t", "v"]].rename(columns={"v": "pao2"})
    lf = lab[(lab["검사코드"] == "L84289") & lab["v"].between(21, 100)][["pid", "t", "v"]].rename(columns={"v": "fio2_lab"}).drop_duplicates(["pid", "t"])
    pa = pa.merge(lf, on=["pid", "t"], how="left")
    ob = pd.read_pickle(OUT / "obs_sofa.pkl")
    ob = ob[ob["pid"].isin(t0.index)]
    of = ob[(ob["항목명"] == "FIO2") & ob["v"].notna()][["pid", "t", "v"]].copy()
    of.loc[of["v"].between(0.21, 1.0), "v"] *= 100
    of = of[of["v"].between(21, 100)].rename(columns={"v": "fio2_obs"}).sort_values("t")
    of["t_obs"] = of["t"]
    pa = pd.merge_asof(pa.sort_values("t"), of, on="t", by="pid", direction="nearest", tolerance=pd.Timedelta("2h"))
    both = pa.dropna(subset=["fio2_lab", "fio2_obs"])
    say(f"\nPaO2 results in window: {len(pa):,}; with analyser FiO2: {pa['fio2_lab'].notna().mean():.3f}; with charted FIO2 +-2 h: {pa['fio2_obs'].notna().mean():.3f}; neither: {(pa['fio2_lab'].isna() & pa['fio2_obs'].isna()).mean():.3f}")
    if len(both):
        df = both["fio2_lab"] - both["fio2_obs"]
        say(f"analyser vs charted FiO2 where both exist (n={len(both):,}): median diff {df.median():.1f}, |diff|<=5: {(df.abs() <= 5).mean():.3f}, |diff|>20: {(df.abs() > 20).mean():.3f}; analyser FiO2 = 21: {(both['fio2_lab'] == 21).mean():.3f}")
    # charted FiO2 is preferred when the analyser value is 21 % but a charted device FiO2 exists (analyser default)
    pa["fio2"] = pa["fio2_lab"]
    use_obs = pa["fio2"].isna() | ((pa["fio2_lab"] == 21) & pa["fio2_obs"].notna())
    pa.loc[use_obs, "fio2"] = pa.loc[use_obs, "fio2_obs"]
    rs = pd.read_pickle(OUT / "obs_resp_weight.pkl")
    rs = rs[rs["pid"].isin(t0.index) & ((rs["임상관찰분류"] == "인공호흡기") | (rs["항목명"] == "고유량산소"))][["pid", "t"]].dropna().sort_values("t")
    rs["t_sup"] = rs["t"]
    pa = pd.merge_asof(pa.sort_values("t"), rs, on="t", by="pid", direction="nearest", tolerance=pd.Timedelta("12h"))
    pa["support"] = pa["t_sup"].notna()
    pa["pf"] = pa["pao2"] / (pa["fio2"] / 100)
    pa["s"] = 4 - cut(pa["pf"], [100, 200, 300, 400])
    pa.loc[~pa["support"] & (pa["s"] > 2), "s"] = 2
    res["pf_min"] = pa.groupby("pid")["pf"].min()
    res["s_resp"] = pa.groupby("pid")["s"].max()
    res["abg_any"] = pa.groupby("pid").size().reindex(res.index).notna()
    say(f"PaO2/FiO2 pairs: {pa['pf'].notna().sum():,}; with respiratory support flag: {pa.loc[pa['pf'].notna(), 'support'].mean():.3f}")

    # ---------- cardiovascular
    ow = in_window(ob, t0)
    mbp = ow[ow["항목명"].isin(["MBP", "ART_MBP", "ABP_MBP"]) & ow["v"].between(20, 200)]
    res["mbp_min"] = mbp.groupby("pid")["v"].min()
    adm = []
    for part, s in SRC.items():
        v = rd(s["base"], "내원", ["환자식별자", "내원식별자"]).drop_duplicates("내원식별자").set_index("내원식별자")["환자식별자"]
        dr = rd(s["drug"], "약품", ["약처방식별자", "내원식별자", "일반명", "ATC 코드"])
        dr = dr[dr["ATC 코드"].isin(VASO_ATC)]
        dr["pid"] = dr["내원식별자"].map(v)
        ns = rd(s["nurse"], "간호수행", ["처방식별자", "수행상태코드", "수행실시일시"])
        ns = ns[ns["수행상태코드"].str.startswith("Y^", na=False) & ns["처방식별자"].isin(dr["약처방식별자"])]
        ns["t"] = pd.to_datetime(ns["수행실시일시"], errors="coerce")
        a = ns.merge(dr.dropna(subset=["pid"]), left_on="처방식별자", right_on="약처방식별자")
        a["drug"] = a["ATC 코드"].map(VASO_ATC)
        adm.append(a[["pid", "t", "drug", "일반명"]])
    adm = pd.concat(adm).dropna(subset=["t"])
    say("\nvasoactive administrations (all time) by ATC group / generic name: " + str(adm.groupby("drug")["일반명"].agg(lambda x: x.value_counts().head(3).to_dict()).to_dict()))
    aw = in_window(adm, t0)
    od = ow[ow["항목명"].isin(OBS_DRUG) & (ow["v"] > 0)].copy()
    od["drug"] = od["항목명"].map(OBS_DRUG)
    for g in ("norepi", "epi", "dopa", "dobu", "vp"):
        res[f"{g}_adm"] = aw[aw["drug"] == g].groupby("pid").size().reindex(res.index).notna()
        res[f"{g}_dose"] = od[od["drug"] == g].groupby("pid")["v"].max()
        res[f"{g}_any"] = res[f"{g}_adm"] | res[f"{g}_dose"].notna()
    say("vasoactive use in window (n patients; administration record / charted dose / either): " +
        "; ".join(f"{g} {int(res[f'{g}_adm'].sum())}/{int(res[f'{g}_dose'].notna().sum())}/{int(res[f'{g}_any'].sum())}" for g in ("norepi", "epi", "dopa", "dobu", "vp")))
    say(f"norepinephrine users with a charted dose: {res.loc[res['norepi_any'], 'norepi_dose'].notna().mean():.3f}; charted norepinephrine max dose median {res['norepi_dose'].median():.3f}, p99 {res['norepi_dose'].quantile(.99):.2f}")
    cv = pd.Series(0.0, index=res.index)
    cv[res["mbp_min"] < 70] = 1
    cv[res["dobu_any"] | res["dopa_any"]] = 2
    cv[(res["dopa_dose"] > 5) | res["norepi_any"] | res["epi_any"] | res["vp_any"]] = 3
    cv[(res["dopa_dose"] > 15) | (res["norepi_dose"].clip(upper=5) > 0.1) | (res["epi_dose"].clip(upper=5) > 0.1)] = 4
    cv[res["mbp_min"].isna() & (cv == 0)] = np.nan
    res["s_cv"] = cv
    res["vaso_any"] = res[["norepi_any", "epi_any", "dopa_any", "vp_any"]].any(axis=1)

    # ---------- CNS
    g = ow[ow["항목명"].isin(["Eye Opening Response", "Verbal Response", "Motor Response"])].copy()
    g["untest"] = (g["항목명"] == "Verbal Response") & g["v"].isna() & g["측정값(텍스트)"].isin(["endotracheal", "tracheal", "VE", "VT"])
    e = g[g["항목명"] == "Eye Opening Response"].groupby(["pid", "t"])["v"].min().rename("E")
    m = g[g["항목명"] == "Motor Response"].groupby(["pid", "t"])["v"].min().rename("M")
    vv = g[g["항목명"] == "Verbal Response"].groupby(["pid", "t"]).agg(V=("v", "min"), untest=("untest", "max"))
    gc = pd.concat([e, m, vv], axis=1).dropna(subset=["E", "M"])
    gc["untest"] = gc["untest"].fillna(False).astype(bool)
    est = (-0.3756 + 0.5713 * gc["M"] + 0.4233 * gc["E"]).clip(1, 5)
    gc["Vuse"] = gc["V"].where(gc["V"].notna(), est.where(gc["untest"]))
    gc["gcs"] = (gc["E"] + gc["M"] + gc["Vuse"]).round()
    gc = gc.dropna(subset=["gcs"]).reset_index()
    say(f"\nGCS assessments in window: {len(gc):,}; verbal not testable (estimated from eye+motor): {gc['untest'].mean():.3f}")
    res["gcs_min"] = gc.groupby("pid")["gcs"].min()
    res["gcs_untest_at_min"] = gc.sort_values("gcs").drop_duplicates("pid").set_index("pid")["untest"]
    res["s_cns"] = 4 - cut(res["gcs_min"], [6, 10, 13, 15])

    # ---------- chronic organ dysfunction (documented up to the index ICU stay)
    dx = pd.concat([rd(s["base"], "진단", ["환자식별자", "진단등록일자", "KCD9 진단코드"]) for s in SRC.values()]).rename(columns={"환자식별자": "pid"})
    dx = dx[dx["pid"].isin(res.index)]
    dx["d"] = pd.to_datetime(dx["진단등록일자"], errors="coerce")
    lim = dx["pid"].map(coh["icu_out"].fillna(coh["icu_in"] + pd.Timedelta("28D")))
    dx = dx[dx["d"].isna() | (dx["d"] <= lim)]
    k = dx["KCD9 진단코드"].fillna("").str.replace(".", "", regex=False)
    res["ckd"] = res.index.isin(dx.loc[k.str.startswith("N18"), "pid"])
    res["cirrhosis"] = res.index.isin(dx.loc[k.str.contains(CIRRH), "pid"])

    # ---------- totals and criterion
    comp = ["s_resp", "s_coag", "s_liver", "s_cv", "s_cns", "s_renal"]
    res["n_comp"] = res[comp].notna().sum(axis=1)
    res["sofa_max"] = res[comp].fillna(0).sum(axis=1)
    res["sofa_delta"] = res["sofa_max"] - res["s_renal"].fillna(0).where(res["ckd"], 0) - res["s_liver"].fillna(0).where(res["cirrhosis"], 0)
    res["sofa_nocns"] = res["sofa_delta"] - res["s_cns"].fillna(0)
    res["sepsis3"] = res["sofa_delta"] >= 2
    res["sepsis3_base0"] = res["sofa_max"] >= 2
    res["sepsis3_nocns"] = res["sofa_nocns"] >= 2
    lac = in_window(pd.read_pickle(OUT / "lab_key.pkl").query("analyte == 'lactate'"), t0, -6, 6)
    lac = lac[lac["v"].between(0.1, 40)].sort_values("h", key=abs)
    res["lactate_t0"] = lac.drop_duplicates("pid").set_index("pid")["v"]
    res["lactate_max6"] = lac.groupby("pid")["v"].max()
    res["shock"] = res["vaso_any"] & (res["lactate_max6"] > 2)

    res["hospital"], res["yr"] = coh["hospital"], coh["yr"]
    say("\ncomponent assessable (share of T0 candidates): " + str(res[comp].notna().mean().round(3).to_dict()))
    say("number of assessable components: " + str(res["n_comp"].value_counts().sort_index().to_dict()))
    say("component score distribution (%; NA = not assessable):")
    say((res[comp].apply(lambda s: s.value_counts(normalize=True, dropna=False)).T * 100).round(1).to_string())
    say(f"\nraw values: platelet min median {res['platelet'].median():.0f}; bilirubin max median {res['bilirubin'].median():.2f}; creatinine max median {res['creatinine'].median():.2f}; "
        f"P/F min median {res['pf_min'].median():.0f}; MBP min median {res['mbp_min'].median():.0f}; GCS min median {res['gcs_min'].median():.0f}")
    say(f"SOFA (worst in window, missing component = 0): median {res['sofa_max'].median():.0f} (IQR {res['sofa_max'].quantile(.25):.0f}-{res['sofa_max'].quantile(.75):.0f})")
    say(f"documented CKD: {int(res['ckd'].sum()):,}; cirrhosis: {int(res['cirrhosis'].sum()):,}")
    say("\n=== flow ===")
    f = res.groupby("hospital").agg(t0_candidates=("sepsis3", "size"), sepsis3_primary=("sepsis3", "sum"), sepsis3_baseline0=("sepsis3_base0", "sum"),
                                    sepsis3_without_cns=("sepsis3_nocns", "sum"), vasopressor=("vaso_any", "sum"), shock=("shock", "sum"))
    f.loc["total"] = f.sum()
    say(f.to_string())
    say(f"Sepsis-3 (primary) share of T0 candidates: {res['sepsis3'].mean():.3f}; baseline-0: {res['sepsis3_base0'].mean():.3f}; without CNS: {res['sepsis3_nocns'].mean():.3f}")
    s3 = res[res["sepsis3"]]
    say(f"among Sepsis-3 (n={len(s3):,}): SOFA median {s3['sofa_max'].median():.0f} (IQR {s3['sofa_max'].quantile(.25):.0f}-{s3['sofa_max'].quantile(.75):.0f}); "
        f"qualifying only through CNS points: {int((s3['sofa_nocns'] < 2).sum()):,}; only through MBP<70 plus one other point: {int(((s3['sofa_delta'] == 2) & (s3['s_cv'] == 1)).sum()):,}")
    say("Sepsis-3 by year and hospital:")
    say(pd.crosstab(s3["yr"], s3["hospital"], margins=True).to_string())
    say("\nlactate within T0 +-6 h missing among Sepsis-3, by hospital: " + str(s3.groupby("hospital")["lactate_t0"].apply(lambda x: round(x.isna().mean(), 3)).to_dict()))
    say("lactate within T0 +-6 h missing among Sepsis-3, by year: " + str(s3.groupby("yr")["lactate_t0"].apply(lambda x: round(x.isna().mean(), 3)).to_dict()))
    say(f"lactate at T0 among Sepsis-3: median {s3['lactate_t0'].median():.2f} mmol/L; >2: {(s3['lactate_t0'] > 2).mean():.3f}; >4: {(s3['lactate_t0'] > 4).mean():.3f}")
    res.drop(columns=["hospital", "yr"]).reset_index().to_pickle(OUT / "cohort_sofa.pkl")
    (OUT / "stage4_sofa_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
