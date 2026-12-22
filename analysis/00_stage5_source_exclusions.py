"""Stage 5: infection source (SAP section 4) and exclusions (SAP section 3) for the Sepsis-3 patients of stage 4.

Source is taken from KCD codes of the index hospital admission (the inpatient visit that contains the index ICU admission).
  pulmonary        J12-J18, J69.0, J85, J86
  intra-abdominal  K35.2-K35.3, K57 with perforation/abscess (K57.0/.2/.4/.8), K63.0-K63.1, K65, K25-K28 with perforation
                   (4th character 1, 2, 5, 6), K55.0, K80.0/.3/.4, K81.0, K83.0, K75.0
Deviations from the SAP text that the data force:
  - chest imaging within 48 h of onset is NOT applied: imaging orders were not extracted from HRS;
  - K85 "with infection" is NOT used: the KCD sub-codes present do not identify infected necrosis reliably; patients whose
    only abdominal code is K85 are counted and reported, not classified as abdominal;
  - "no abdominal source-control procedure" for the pulmonary group is applied with operating-room procedures only
    (percutaneous/endoscopic drainage is not in the 수술_시술 tab): abdominal operation from T0-2 d to T0+7 d;
  - outside-hospital care > 6 h is not identifiable; transfers-in through the emergency department are flagged only.
Exclusions are applied in the SAP order; nothing here uses exposure or outcome values except death time / ICU discharge
for the 24-h rule and body weight for the missing-weight rule.
Outputs: data_derived/cohort_stage5.pkl (patient-level, local only), stage5_source_summary.txt (aggregates only).
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
PNEU = r"^(?:J1[2-8]|J690|J85|J86)"
ABD = r"^(?:K352|K353|K57[0248]|K630|K631|K65|K2[5-8][1256]|K550|K800|K803|K804|K810|K830|K750)"
ABD_OP = (r"lapar|cholecystectomy|append|hartmann|colectomy|anterior resection|gastrectomy|omentopexy|ileostomy|colostomy|cecectomy|"
          r"bowel|intestin|adhesiolysis|pancrea|hepatectomy|sectionectomy|bile duct|choledoch|hepaticojejun|splenectomy|gastrojejun|"
          r"whipple|peritone|primary closure|enterectomy|segmentectomy of liver|drainage of (?:liver|intra|abdom|pelvi)")
L = []


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def rd(tab, cols):
    return pd.concat([pd.read_csv(glob.glob(str(RAW / f"dt_{b}_{tab}_*.csv"))[0], dtype=str, encoding="utf-8-sig", usecols=cols) for b in ("1783", "1784")]).rename(columns={"환자식별자": "pid"})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    c = pd.read_pickle(OUT / "cohort_prelim.pkl").set_index("pid")
    s = pd.read_pickle(OUT / "cohort_sofa.pkl").set_index("pid")
    d = c.loc[s.index[s["sepsis3"]]].copy()
    d = d.join(s[["sofa_max", "sofa_delta", "sepsis3_nocns", "sepsis3_base0", "vaso_any", "shock", "ckd", "cirrhosis"]])
    say(f"Sepsis-3 patients entering stage 5: {len(d):,}")

    # index hospital admission
    v = rd("내원", ["환자식별자", "내원식별자", "내원시작일시", "내원종료일시", "내원유형", "퇴원형태"])
    v = v[v["pid"].isin(d.index) & (v["내원유형"] == "입원")].copy()
    v["a"], v["b"] = pd.to_datetime(v["내원시작일시"], errors="coerce"), pd.to_datetime(v["내원종료일시"], errors="coerce")
    v["icu_in"] = v["pid"].map(d["icu_in"])
    iv = v[(v["a"] <= v["icu_in"] + pd.Timedelta("1h")) & (v["b"].isna() | (v["b"] >= v["icu_in"]))].sort_values("a").drop_duplicates("pid", keep="last").set_index("pid")
    d["adm_in"], d["adm_out"], d["visit"] = iv["a"], iv["b"], iv["내원식별자"]
    say(f"index inpatient admission found: {d['visit'].notna().sum():,}")

    dx = rd("진단", ["환자식별자", "내원식별자", "진단등록일자", "KCD9 진단코드"])
    dx = dx[dx["pid"].isin(d.index)].copy()
    dx["k"] = dx["KCD9 진단코드"].fillna("").str.replace(".", "", regex=False)
    dx["reg"] = pd.to_datetime(dx["진단등록일자"], errors="coerce")
    dxi = dx[dx["내원식별자"].isin(d["visit"].dropna())].copy()
    dxi["dd"] = (dxi["reg"] - dxi["pid"].map(d["t0"]).dt.normalize()).dt.days

    def has(pat, frame=dxi):
        return d.index.isin(frame.loc[frame["k"].str.contains(pat), "pid"])

    d["pneu"], d["abd"] = has(PNEU), has(ABD)
    d["k85_only"] = has(r"^K85") & ~d["abd"]
    near = dxi[dxi["dd"].between(-3, 3)]
    d["pneu_near"], d["abd_near"] = has(PNEU, near), has(ABD, near)

    op = rd("수술_시술", ["환자식별자", "수술/시술 시작일시", "수술/시술명", "접수구분"])
    op = op[op["pid"].isin(d.index)].copy()
    op["t"] = pd.to_datetime(op["수술/시술 시작일시"], errors="coerce")
    op["dh"] = (op["t"] - op["pid"].map(d["t0"])).dt.total_seconds() / 3600
    op["abd"] = op["수술/시술명"].str.contains(ABD_OP, case=False, na=False) & ~op["수술/시술명"].str.contains("ventriculoperitoneal", case=False, na=False)
    say("abdominal operation names matched (top 25): " + str(op.loc[op["abd"], "수술/시술명"].value_counts().head(25).to_dict()))
    say("operations in T0-2 d..T0+7 d not matched as abdominal (top 25): " + str(op.loc[~op["abd"] & op["dh"].between(-48, 168), "수술/시술명"].value_counts().head(25).to_dict()))
    w = op[op["dh"].between(-48, 168)]
    d["abd_op"] = d.index.isin(w.loc[w["abd"], "pid"])
    d["abd_op_emerg"] = d.index.isin(w.loc[w["abd"] & (w["접수구분"] == "응급수술"), "pid"])
    d["elective_op_before"] = d.index.isin(op.loc[(op["접수구분"] == "정규수술") & op["dh"].between(-168, 0), "pid"])
    d["transplant_op"] = d.index.isin(op.loc[op["수술/시술명"].str.contains("transplant", case=False, na=False) & op["t"].between(op["pid"].map(d["adm_in"]), op["pid"].map(d["adm_out"]).fillna(pd.Timestamp.max)), "pid"])

    src = pd.Series("neither", index=d.index)
    src[d["pneu"] & ~d["abd"] & ~d["abd_op"]] = "pulmonary"
    src[d["abd"] & ~d["pneu"]] = "abdominal"
    src[d["pneu"] & (d["abd"] | d["abd_op"])] = "both"
    d["source"] = src
    say("\nsource (codes in the index admission) by hospital:")
    say(pd.crosstab(d["source"], d["hospital"], margins=True).to_string())
    say(f"pulmonary code but abdominal operation near onset (moved to 'both'): {int((d['pneu'] & ~d['abd'] & d['abd_op']).sum()):,}")
    say(f"only abdominal code is K85 (acute pancreatitis; left as not abdominal): {int(d['k85_only'].sum()):,}, of whom without pneumonia code: {int((d['k85_only'] & ~d['pneu']).sum()):,}")
    for g, col in (("pulmonary", "pneu_near"), ("abdominal", "abd_near")):
        x = d[d["source"] == g]
        say(f"{g}: qualifying code registered within T0 +-3 d: {x[col].mean():.3f}; elective operation in the 7 d before T0: {x['elective_op_before'].mean():.3f}; abdominal operation T0-2 d..+7 d: {x['abd_op'].mean():.3f} (emergency {x['abd_op_emerg'].mean():.3f})")
    say("neither group, most frequent 3-character codes in the index admission (patients): " +
        str(dxi[dxi["pid"].isin(d.index[d["source"] == "neither"])].assign(k3=lambda x: x["k"].str[:3]).groupby("k3")["pid"].nunique().sort_values(ascending=False).head(30).to_dict()))

    # exclusions
    d["x_covid"] = has(r"^U071")
    before = dx[dx["reg"] < dx["pid"].map(d["adm_in"]).dt.normalize()]
    upto = dx[dx["reg"].isna() | (dx["reg"] <= dx["pid"].map(d["adm_out"]).fillna(pd.Timestamp.max))]
    d["x_dialysis"] = has(r"^(?:Z49|Z992)", before) | (has(r"^N185", upto) & has(r"^(?:Z49|Z992)", upto))
    d["x_transplant"] = d["transplant_op"]
    d["x_early"] = (d["death_t"].notna() & (d["death_t"] <= d["t0"] + pd.Timedelta("24h"))) | (d["icu_out"].notna() & (d["icu_out"] <= d["t0"] + pd.Timedelta("24h")))
    d["x_early_death"] = d["death_t"].notna() & (d["death_t"] <= d["t0"] + pd.Timedelta("24h"))
    d["x_weight"] = d["weight"].isna()
    er = rd("응급환자정보", ["환자식별자", "내원시작일시", "내원경로코드"])
    er = er[er["pid"].isin(d.index)].copy()
    er["t"] = pd.to_datetime(er["내원시작일시"], errors="coerce")
    er["dh"] = (er["pid"].map(d["icu_in"]) - er["t"]).dt.total_seconds() / 3600
    er = er[er["dh"].between(0, 72)]
    say(f"\nemergency-department record within 72 h before ICU admission: {er['pid'].nunique():,} patients; arrival route code: {er['내원경로코드'].value_counts(dropna=False).to_dict()}")
    d["er_transfer_in"] = d.index.isin(er.loc[er["내원경로코드"] == "2", "pid"])

    say("\n=== flow (sequential) ===")
    rows = []
    cur = d[d["source"].isin(["pulmonary", "abdominal"])]

    def step(label, frame):
        r = {"step": label, "total": len(frame)}
        for h in ("목동병원", "서울병원"):
            for g in ("pulmonary", "abdominal"):
                r[f"{h[:2]}_{g[:4]}"] = int(((frame["hospital"] == h) & (frame["source"] == g)).sum())
        rows.append(r)

    say(f"Sepsis-3 {len(d):,} -> excluded for source: neither {int((d['source'] == 'neither').sum()):,}, both {int((d['source'] == 'both').sum()):,}")
    step("pulmonary or abdominal", cur)
    # SAP Amendment 3: only death within 24 h is an exclusion; early ICU discharge alive and missing weight are kept
    for label, col in (("COVID-19 (U07.1)", "x_covid"), ("maintenance dialysis", "x_dialysis"), ("transplantation in admission", "x_transplant"),
                       ("death <= 24 h after T0", "x_early_death")):
        say(f"  excluded - {label}: {int(cur[col].sum()):,}")
        cur = cur[~cur[col]]
        step("after " + label, cur)
    say(pd.DataFrame(rows).to_string(index=False))
    d["eligible"] = d.index.isin(cur.index)
    d["early_icu_discharge"] = d["x_early"] & ~d["x_early_death"]
    cur = d[d["eligible"]]
    say(f"kept under Amendment 3 (flags for sensitivity analyses): ICU discharge alive <= 24 h after T0 {int(cur['early_icu_discharge'].sum()):,}; missing weight {int(cur['x_weight'].sum()):,} "
        f"(by hospital {cur.groupby('hospital')['x_weight'].sum().to_dict()}); original-rule cohort would be {int((~cur['early_icu_discharge'] & ~cur['x_weight']).sum()):,}")
    say(f"qualifying code registered within T0 +-3 d (sensitivity definition): {int(((cur['source'] == 'pulmonary') & cur['pneu_near']).sum()):,} pulmonary, {int(((cur['source'] == 'abdominal') & cur['abd_near']).sum()):,} abdominal")
    say(f"\neligible cohort: {len(cur):,}; pulmonary {int((cur['source'] == 'pulmonary').sum()):,}, abdominal {int((cur['source'] == 'abdominal').sum()):,}")
    say("eligible by year and source:")
    say(pd.crosstab(cur["yr"], [cur["hospital"], cur["source"]], margins=True).to_string())
    say(f"not applied (not identifiable): outside care > 6 h. Flag only - ED arrival coded as transfer from another institution: {int(cur['er_transfer_in'].sum()):,} of eligible (code meaning to be confirmed)")
    say(f"eligible, Sepsis-3 without CNS points: {int(cur['sepsis3_nocns'].sum()):,}; with vasopressor: {int(cur['vaso_any'].sum()):,}; charted 24-h exposure present: {cur['ch24_on_kg'].notna().mean():.3f}; VFD-28 defined: {cur['vfd28_main'].notna().mean():.3f}")
    d.reset_index().to_pickle(OUT / "cohort_stage5.pkl")
    (OUT / "stage5_source_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
