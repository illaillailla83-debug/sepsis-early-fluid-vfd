"""MIMIC-IV v3.1, stage B: Sepsis-3 cohort, exposure, outcome and covariates (SAP Amendment 4, item 2).

Definitions mirror the hospital cohort (Amendment 3) where the data allow; differences are listed in the log.
Exposure and outcome are anchored at ICU admission (pre-ICU fluid is not recorded in MIMIC-IV).
Writes OUT/mimic_analysis.pkl (local) and data_derived/mimic_cohort_summary.txt (aggregates only).
Usage: python -P analysis/21_mimic_cohort.py <path to microbiologyevents.csv.gz>
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("path/to/mimic-iv-3.1")
OUT = Path("path/to/local_mimic_folder")
ROOT = Path(__file__).resolve().parents[1]
ABX = (r"vancomycin|cefepime|ceftriaxone|piperacillin|meropenem|levofloxacin|ciprofloxacin|metronidazole|ampicillin|cefazolin|"
       r"azithromycin|ceftazidime|gentamicin|tobramycin|amikacin|linezolid|daptomycin|clindamycin|doxycycline|sulfameth|nafcillin|"
       r"oxacillin|penicillin|amoxicillin|ertapenem|imipenem|aztreonam|cefoxitin|cefuroxime|cefpodoxime|moxifloxacin|erythromycin|"
       r"tigecycline|ceftaroline|cefotetan|cephalexin|minocycline|colistin|polymyxin b|ceftolozane|cefotaxime|dicloxacillin")
ROUTE_OK = r"^(?:IV|IV DRIP|IV BOLUS|IVPB|PO|PO/NG|NG|IM|ORAL|PO OR ENTERAL TUBE|ENTERAL TUBE)"
IV_CAT = r"^(?:01|02|03|04|05|08|10|12)-"
L = []


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def hours(t, ref):
    return (t - ref).dt.total_seconds() / 3600


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    c = pd.read_pickle(OUT / "candidates.pkl")
    c[["pulm", "abd", "icd10_era"]] = c[["pulm", "abd", "icd10_era"]].astype(bool)
    intime = c.set_index("subject_id")["intime"]
    subj = set(c["subject_id"])
    say(f"candidates (adult first ICU stay with pulmonary or abdominal code): {len(c):,}")

    # ---- suspected infection
    mb = pd.read_csv(sys.argv[1], usecols=["subject_id", "chartdate", "charttime", "spec_type_desc"], low_memory=False)
    mb = mb[mb["subject_id"].isin(subj) & ~mb["spec_type_desc"].astype(str).str.contains("SCREEN", case=False)]
    mb["tc"] = pd.to_datetime(mb["charttime"], errors="coerce").fillna(pd.to_datetime(mb["chartdate"], errors="coerce"))
    mb = mb[["subject_id", "tc"]].dropna().drop_duplicates()
    mb = mb[hours(mb["tc"], mb["subject_id"].map(intime)).between(-72, 48)]
    parts = []
    for ch in pd.read_csv(SRC / "hosp/prescriptions.csv.gz", usecols=["subject_id", "starttime", "drug", "route"], chunksize=3_000_000, low_memory=False):
        ch = ch[ch["subject_id"].isin(subj)]
        ch = ch[ch["drug"].astype(str).str.contains(ABX, case=False, regex=True) & ch["route"].astype(str).str.upper().str.match(ROUTE_OK)]
        parts.append(ch)
    rx = pd.concat(parts)
    rx["ta"] = pd.to_datetime(rx["starttime"], errors="coerce")
    rx = rx[["subject_id", "ta"]].dropna().drop_duplicates()
    rx = rx[hours(rx["ta"], rx["subject_id"].map(intime)).between(-72, 100)]
    pr = mb.merge(rx, on="subject_id")
    gap = hours(pr["ta"], pr["tc"])
    pr = pr[gap.between(-24, 72)]
    pr["t0"] = pr[["tc", "ta"]].min(axis=1)
    pr = pr[hours(pr["t0"], pr["subject_id"].map(intime)).between(-48, 24)]
    # Ties in t0 are broken by the antibiotic time, so that t0_abx is the FIRST antibiotic paired with the onset, as in the
    # hospital script.
    first = pr.sort_values(["t0", "ta"]).drop_duplicates("subject_id").set_index("subject_id")
    c["t0"], c["t0_abx"] = c["subject_id"].map(first["t0"]), c["subject_id"].map(first["ta"])
    say(f"suspected infection with onset -48 h..+24 h of ICU admission: {c['t0'].notna().sum():,}")
    c = c[c["t0"].notna()].reset_index(drop=True)
    t0 = c.set_index("subject_id")["t0"]
    c["abx_delay_h"] = hours(c["t0_abx"], c["t0"])
    say(f"onset to first antibiotic (prescription start time), h: median {c['abx_delay_h'].median():.1f} "
        f"(IQR {c['abx_delay_h'].quantile(.25):.1f}-{c['abx_delay_h'].quantile(.75):.1f}); exactly 0: {(c['abx_delay_h'] == 0).mean():.3f}")

    # ---- events
    chart = pd.read_pickle(OUT / "chart.pkl")
    lab = pd.read_pickle(OUT / "lab.pkl")
    inp = pd.read_pickle(OUT / "input.pkl")
    proc = pd.read_pickle(OUT / "proc.pkl")
    for d, tcol in ((chart, "charttime"), (lab, "charttime"), (inp, "starttime"), (proc, "starttime")):
        d.drop(d.index[~d["subject_id"].isin(set(c["subject_id"]))], inplace=True)
        d["h0"] = hours(d[tcol], d["subject_id"].map(t0))            # hours from onset
        d["hi"] = hours(d[tcol], d["subject_id"].map(intime))        # hours from ICU admission
    inp["endtime"], proc["endtime"] = pd.to_datetime(inp["endtime"]), pd.to_datetime(proc["endtime"])
    S = lambda s: c["subject_id"].map(s)
    sw = lambda d: d[d["h0"].between(-48, 24)]                        # SOFA window

    # respiratory: arterial PaO2 / FiO2
    spec = lab[lab["itemid"] == 52033][["specimen_id", "value"]].drop_duplicates("specimen_id").set_index("specimen_id")["value"].astype(str)
    po2 = lab[(lab["itemid"] == 50821) & lab["valuenum"].between(20, 700)].copy()
    po2 = po2[po2["specimen_id"].map(spec).str.contains("ART", na=False)]
    fio2 = chart[(chart["itemid"] == 223835) & chart["valuenum"].notna()][["subject_id", "charttime", "valuenum"]].copy()
    fio2["f"] = np.where(fio2["valuenum"] <= 1, fio2["valuenum"] * 100, fio2["valuenum"])
    fio2 = fio2[fio2["f"].between(21, 100)].sort_values("charttime")
    po2 = pd.merge_asof(po2.sort_values("charttime"), fio2[["subject_id", "charttime", "f"]], on="charttime", by="subject_id",
                        direction="nearest", tolerance=pd.Timedelta(hours=2))
    po2["pf"] = po2["valuenum"] / (po2["f"] / 100)
    vent = proc[proc["itemid"].isin([225792, 225794])]
    dev = chart[(chart["itemid"] == 226732) & chart["value"].astype(str).str.contains("High flow|Endotracheal|Tracheostomy|Bipap|CPAP", case=False)]
    sup_t = pd.concat([vent[["subject_id", "starttime"]].rename(columns={"starttime": "t"}), dev[["subject_id", "charttime"]].rename(columns={"charttime": "t"})])
    sup_ids = set(sup_t.loc[hours(sup_t["t"], sup_t["subject_id"].map(t0)).between(-60, 36), "subject_id"])
    pfw = sw(po2).dropna(subset=["pf"])
    pf_min = pfw.groupby("subject_id")["pf"].min()
    c["pf_min"] = S(pf_min)
    r = np.select([c["pf_min"] < 100, c["pf_min"] < 200, c["pf_min"] < 300, c["pf_min"] < 400], [4, 3, 2, 1], 0).astype(float)
    r = np.where((r >= 3) & ~c["subject_id"].isin(sup_ids), 2, r)
    c["s_resp"] = np.where(c["pf_min"].isna(), np.nan, r)

    def labmin(ids, lo, hi, how="min", win=sw):
        x = win(lab[lab["itemid"].isin(ids) & lab["valuenum"].between(lo, hi)])
        return getattr(x.groupby("subject_id")["valuenum"], how)()

    c["platelet"] = S(labmin([51265], 1, 2000))
    c["bilirubin"] = S(labmin([50885], 0.05, 80, "max"))
    c["creatinine"] = S(labmin([50912], 0.1, 30, "max"))
    c["albumin"] = S(labmin([50862], 0.5, 7))
    c["hb"] = S(labmin([51222], 2, 25))
    c["wbc"] = S(labmin([51301], 0.05, 500, "max"))
    lac = lab[lab["itemid"].isin([50813, 52442]) & lab["valuenum"].between(0.1, 40) & lab["h0"].between(-6, 6)].sort_values("h0")
    c["lactate_t0"] = S(lac.drop_duplicates("subject_id").set_index("subject_id")["valuenum"])
    pt = lambda v, cuts: np.where(v.isna(), np.nan, np.select([v < cuts[3], v < cuts[2], v < cuts[1], v < cuts[0]], [4, 3, 2, 1], 0))
    c["s_coag"] = pt(c["platelet"], (150, 100, 50, 20))
    up = lambda v, cuts: np.where(v.isna(), np.nan, np.select([v >= cuts[3], v >= cuts[2], v >= cuts[1], v >= cuts[0]], [4, 3, 2, 1], 0))
    c["s_liver"] = up(c["bilirubin"], (1.2, 2.0, 6.0, 12.0))
    c["s_renal"] = up(c["creatinine"], (1.2, 2.0, 3.5, 5.0))

    # cardiovascular
    mapv = sw(chart[chart["itemid"].isin([220052, 220181]) & chart["valuenum"].between(20, 200)])
    c["mbp_min"] = S(mapv.groupby("subject_id")["valuenum"].min())
    vas = inp[inp["itemid"].isin([221906, 221289, 229617, 222315, 221662, 221653, 221749, 229630, 229632])].copy()
    vas = vas[vas["h0"].between(-48, 24)]
    rate = vas["rate"].where(vas["rateuom"].astype(str).str.contains("mcg/kg/min"))
    ne = vas["itemid"].isin([221906, 221289, 229617])
    hi_dose = set(vas.loc[(ne & (rate > 0.1)) | ((vas["itemid"] == 221662) & (rate > 15)), "subject_id"])
    any3 = set(vas.loc[ne | vas["itemid"].isin([222315, 221749, 229630, 229632]) | ((vas["itemid"] == 221662) & (rate > 5)), "subject_id"])
    any2 = set(vas.loc[vas["itemid"].isin([221662, 221653]), "subject_id"])
    c["vaso_any"] = c["subject_id"].isin(set(vas.loc[~vas["itemid"].isin([221653]), "subject_id"])).astype(float)
    c["norepi_dose"] = S(vas[vas["itemid"] == 221906].assign(r=rate).groupby("subject_id")["r"].max())
    cv = np.select([c["subject_id"].isin(hi_dose), c["subject_id"].isin(any3), c["subject_id"].isin(any2), c["mbp_min"] < 70], [4, 3, 2, 1], 0).astype(float)
    c["s_cv"] = np.where(c["mbp_min"].isna() & (cv == 0), np.nan, cv)

    # CNS
    g = sw(chart[chart["itemid"].isin([220739, 223900, 223901])]).copy()
    g["k"] = g["itemid"].map({220739: "e", 223900: "v", 223901: "m"})
    g["ett"] = (g["k"] == "v") & g["value"].astype(str).str.contains("ETT|Trach", case=False)
    w = g.pivot_table(index=["subject_id", "charttime"], columns="k", values="valuenum", aggfunc="min")
    w["ett"] = g[g["k"] == "v"].groupby(["subject_id", "charttime"])["ett"].max()
    w = w.dropna(subset=["e", "m"])
    w["v2"] = np.where(w["ett"].fillna(False).astype(bool) | w["v"].isna(), (-0.3756 + 0.5713 * w["m"] + 0.4233 * w["e"]).round().clip(1, 5), w["v"])
    w["gcs"] = w["e"] + w["m"] + w["v2"]
    c["gcs_min"] = S(w.groupby("subject_id")["gcs"].min())
    c["s_cns"] = np.where(c["gcs_min"].isna(), np.nan, np.select([c["gcs_min"] < 6, c["gcs_min"] < 10, c["gcs_min"] < 13, c["gcs_min"] < 15], [4, 3, 2, 1], 0))

    # comorbidity flags and baseline
    dx = pd.read_pickle(OUT / "dx.pkl")
    dx["hadm_id"] = dx["hadm_id"].astype("int64")
    code, v9 = dx["icd_code"].str.strip(), dx["icd_version"] == "9"
    flag = lambda p9, p10: c["hadm_id"].isin(set(dx.loc[np.where(v9, code.str.match(p9), code.str.match(p10)).astype(bool), "hadm_id"])).astype(float)
    c["ckd_any"] = flag(r"^585", r"^N18")
    c["cirrhosis"] = flag(r"^(?:5712|5715|5716|456[012])", r"^(?:K703|K717|K721|K74|K766|I85)")
    c["hf"], c["cpd"] = flag(r"^428", r"^I50"), flag(r"^(?:49[0-6]|50[0-5])", r"^(?:J4[0-7]|J6[0-7])")
    c["liver"] = flag(r"^(?:571|5722|5723|5724|5728|456[012])", r"^(?:K70|K71|K72|K73|K74|K76|I85)")
    c["cancer"], c["dm"] = flag(r"^(?:1[4-9]\d|20[0-8])", r"^C"), flag(r"^250", r"^E1[0-4]")
    c["x_covid"] = flag(r"^ZZZ", r"^U071") == 1
    c["x_dialysis"] = flag(r"^(?:5856|V4511|V56)", r"^(?:N186|Z992|Z49)") == 1
    pc = pd.read_csv(SRC / "hosp/procedures_icd.csv.gz", dtype=str)
    pc = pc[pc["hadm_id"].astype("int64").isin(c["hadm_id"])]
    tx = np.where(pc["icd_version"] == "9", pc["icd_code"].str.match(r"^(?:335|336|3751|4697|505|528|5569)"), pc["icd_code"].str.match(r"^(?:02Y|0BY|0DY|0FY|0TY)"))
    c["x_transplant"] = c["hadm_id"].isin(set(pc.loc[tx, "hadm_id"].astype("int64")))
    comp = c[["s_resp", "s_coag", "s_liver", "s_cv", "s_cns", "s_renal"]].fillna(0).copy()
    c["sofa_max"] = comp.sum(axis=1)
    comp.loc[c["ckd_any"] == 1, "s_renal"] = 0
    comp.loc[c["cirrhosis"] == 1, "s_liver"] = 0
    c["sepsis3"] = comp.sum(axis=1) >= 2
    say(f"Sepsis-3 (SOFA >= 2 above baseline): {c['sepsis3'].sum():,}")
    c = c[c["sepsis3"]].reset_index(drop=True)
    c["source"] = np.select([c["pulm"] & c["abd"], c["pulm"]], ["both", "pulmonary"], "abdominal")
    say(f"source: {c['source'].value_counts().to_dict()}")
    c = c[c["source"] != "both"]
    death_h = hours(c["deathtime"], c["intime"])
    c["x_early_death"] = death_h < 24
    for x in ("x_covid", "x_dialysis", "x_transplant", "x_early_death"):
        say(f"excluded {x}: {int(c[x].sum()):,}")
    c = c[~(c["x_covid"] | c["x_dialysis"] | c["x_transplant"] | c["x_early_death"])].reset_index(drop=True)
    say(f"eligible: {len(c):,} ({c['source'].value_counts().to_dict()}); ICD-10 era share {c['icd10_era'].mean():.3f}")
    keep = set(c["subject_id"])
    S = lambda s: c["subject_id"].map(s)

    # ---- exposure: IV volume, ICU admission to +24 h (and +6 h)
    x = inp[inp["subject_id"].isin(keep) & (inp["statusdescription"] != "Rewritten")].copy()
    uom = x["amountuom"].astype(str).str.lower()
    x["ml"] = np.where(uom == "ml", x["amount"], np.where(uom == "l", x["amount"] * 1000, np.nan))
    x = x.dropna(subset=["ml"])
    say("input categories, share of total charted mL in the first 24 ICU hours (rows starting in window):\n" +
        (x[x["hi"].between(0, 24)].groupby("ordercategoryname")["ml"].sum() / x.loc[x["hi"].between(0, 24), "ml"].sum()).round(3).to_string())
    iv = x[x["ordercategoryname"].astype(str).str.match(IV_CAT)]
    it = iv["subject_id"].map(intime)
    dur = (iv["endtime"] - iv["starttime"]).dt.total_seconds().clip(lower=60)
    for nm, h in (("vol24_icu", 24), ("vol6_icu", 6)):
        ov = (np.minimum(iv["endtime"], it + pd.Timedelta(hours=h)) - np.maximum(iv["starttime"], it)).dt.total_seconds().clip(lower=0)
        c[nm] = S((iv["ml"] * ov / dur).groupby(iv["subject_id"]).sum())
    bl = x[x["ordercategoryname"].astype(str).str.match(r"^07-") & x["hi"].between(0, 24)]
    c["blood_ml_24h"] = S(bl.groupby("subject_id")["ml"].sum()).fillna(0)
    wt = chart[(chart["itemid"] == 226512) & chart["valuenum"].between(25, 250)].groupby("subject_id")["valuenum"].first()
    wt2 = inp[inp["patientweight"].between(25, 250)].groupby("subject_id")["patientweight"].median()
    c["weight"] = S(wt).fillna(S(wt2))
    ht = chart[(chart["itemid"] == 226730) & chart["valuenum"].between(120, 220)].groupby("subject_id")["valuenum"].first()
    c["height"] = S(ht)
    c["bmi"] = c["weight"] / (c["height"] / 100) ** 2
    c["fluid24_icu"], c["fluid6_icu"] = c["vol24_icu"] / c["weight"], c["vol6_icu"] / c["weight"]

    # ---- vitals / respiratory support at ICU admission
    bw = lambda ids, lo, hi_: chart[chart["itemid"].isin(ids) & chart["valuenum"].between(lo, hi_) & chart["h0"].between(-48, 24)].groupby("subject_id")["valuenum"].max()
    c["hr_max"], c["rr_max"] = S(bw([220045], 20, 250)), S(bw([220210], 4, 70))
    tc = chart[chart["itemid"].isin([223761, 223762]) & chart["h0"].between(-48, 24)].copy()
    tc["c"] = np.where(tc["itemid"] == 223761, (tc["valuenum"] - 32) / 1.8, tc["valuenum"])
    c["temp_max"] = S(tc[tc["c"].between(30, 43)].groupby("subject_id")["c"].max())
    inv = proc[proc["itemid"] == 225792]
    at = lambda d, tcol: set(d.loc[(hours(d[tcol], d["subject_id"].map(intime)) <= 6) & (hours(d["endtime"] if "endtime" in d else d[tcol], d["subject_id"].map(intime)) >= -6), "subject_id"])
    inv_ids, niv_ids = at(inv, "starttime"), at(proc[proc["itemid"] == 225794], "starttime")
    hf = chart[(chart["itemid"] == 226732) & chart["value"].astype(str).str.contains("High flow", case=False) & chart["hi"].between(-6, 6)]
    c["resp_t0"] = np.select([c["subject_id"].isin(inv_ids), c["subject_id"].isin(niv_ids), c["subject_id"].isin(set(hf["subject_id"]))],
                             ["invasive", "NIV", "HFNC"], "none/low-flow")

    # ---- outcomes anchored at ICU admission
    iv_ = inv[inv["subject_id"].isin(keep)].copy()
    iv_["d_end"] = hours(iv_["endtime"], iv_["subject_id"].map(intime)) / 24
    iv_["d_start"] = iv_["hi"] / 24
    iv_ = iv_[(iv_["d_start"] <= 28) & (iv_["d_end"] >= 0)]
    last, first_ = iv_.groupby("subject_id")["d_end"].max().clip(upper=28), iv_.groupby("subject_id")["d_start"].min()
    c["imv_last_d"], c["imv_first_d"] = S(last), S(first_)
    dd = hours(c["deathtime"], c["intime"]) / 24
    c["mort28"] = (dd <= 28).astype(float)
    c["mort_hosp"] = c["hospital_expire_flag"].astype(float)
    v = np.where(c["imv_last_d"].isna(), 28, np.where(c["imv_last_d"] > 26, 0, 28 - np.ceil(c["imv_last_d"])))
    c["vfd28"] = np.where(c["mort28"] == 1, 0, v).astype(float)
    c["male"] = (c["gender"] == "M").astype(float)
    c["pulm_src"] = (c["source"] == "pulmonary").astype(int)
    c["shock"] = ((c["vaso_any"] == 1) & (c["lactate_t0"] > 2)).astype(float)
    c.to_pickle(OUT / "mimic_analysis.pkl")

    q = lambda s: f"{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})"
    for s_, g in c.groupby("source"):
        say(f"[{s_}] n={len(g):,}; age {q(g['age'])}; male {g['male'].mean():.3f}; SOFA {q(g['sofa_max'])}; vasopressor {g['vaso_any'].mean():.3f}; "
            f"lactate {q(g['lactate_t0'].dropna())}; invasive ventilation at ICU admission {(g['resp_t0'] == 'invasive').mean():.3f}; "
            f"fluid 0-24 h ICU mL/kg {q(g['fluid24_icu'].dropna())}; 0-6 h {q(g['fluid6_icu'].dropna())}; VFD-28 mean {g['vfd28'].mean():.1f}; "
            f"28-d death {g['mort28'].mean():.3f}; hospital death {g['mort_hosp'].mean():.3f}")
    say("missing fraction: " + str(c[["weight", "height", "fluid24_icu", "lactate_t0", "pf_min", "bilirubin", "albumin", "gcs_min", "mbp_min", "norepi_dose"]].isna().mean().round(3).to_dict()))
    say("differences from the hospital definition: exposure/outcome anchored at ICU admission; source from undated discharge ICD codes; "
        "'both' = codes of both sources (no operating-room rule); ICD-9 diverticulitis codes do not specify perforation and are not used; "
        "phenylephrine counted as cardiovascular SOFA 3; maintenance dialysis from ESRD/dialysis-status codes; anchor-shifted calendar years.")
    (ROOT / "data_derived" / "mimic_cohort_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
