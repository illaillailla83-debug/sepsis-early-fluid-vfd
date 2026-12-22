"""MIMIC-IV v3.1, stage A: candidate stays and windowed extracts (SAP Amendment 4, item 2).

Candidates = first ICU stay of adults (>= 18 y) whose hospital admission carries a pulmonary or intra-abdominal ICD code
(mapping below, checked against d_icd_diagnoses titles). For these stays, chart, laboratory, input and
procedure events from ICU admission - 72 h to + 48 h are written to a local folder. No outcome is tabulated here.
Prints aggregates only. MIMIC-IV data stay on this machine (PhysioNet DUA: no sharing with third parties or online services).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("path/to/mimic-iv-3.1")
OUT = Path("path/to/local_mimic_folder")
OUT.mkdir(exist_ok=True)

PULM10, PULM9 = r"^(?:J1[2-8]|J690|J85|J86)", r"^(?:48[0-6]|5070|510|513)"
ABD10 = r"^(?:K352|K353|K57[0248]|K630|K631|K65|K2[5-8][1256]|K550|K800|K803|K804|K810|K830|K750)"
ABD9 = r"^(?:5400|5401|53[1-4][1256]|5570|5670|5671|5672|5678|5679|5695|56983|5720|574[0368]|5750|5761)"
CHART = {220045: "hr", 220210: "rr", 223761: "temp_f", 223762: "temp_c", 220052: "map", 220181: "map", 220277: "spo2",
         223835: "fio2", 220739: "gcs_e", 223900: "gcs_v", 223901: "gcs_m", 226512: "weight", 226730: "height_cm", 226732: "o2_device"}
LAB = {51265: "platelet", 50885: "bilirubin", 50912: "creatinine", 50821: "po2", 50813: "lactate", 52442: "lactate", 52033: "specimen",
       50862: "albumin", 51222: "hb", 51301: "wbc", 50889: "crp", 50816: "fio2_bg"}


def say(s):
    print(s, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t00 = time.time()
    icu = pd.read_csv(SRC / "icu/icustays.csv.gz", parse_dates=["intime", "outtime"])
    icu = icu.sort_values("intime").drop_duplicates("subject_id")
    pat = pd.read_csv(SRC / "hosp/patients.csv.gz")
    adm = pd.read_csv(SRC / "hosp/admissions.csv.gz", parse_dates=["admittime", "dischtime", "deathtime"])
    c = icu.merge(pat, on="subject_id").merge(adm[["hadm_id", "admittime", "dischtime", "deathtime", "admission_type", "admission_location",
                                                   "hospital_expire_flag"]], on="hadm_id")
    c["age"] = c["anchor_age"] + c["intime"].dt.year - c["anchor_year"]
    say(f"first ICU stays: {len(c):,}; adults (>=18): {(c['age'] >= 18).sum():,}")
    c = c[c["age"] >= 18]
    dx = pd.read_csv(SRC / "hosp/diagnoses_icd.csv.gz", dtype=str)
    dx = dx[dx["hadm_id"].isin(c["hadm_id"].astype(str))]
    v9, code = dx["icd_version"] == "9", dx["icd_code"].str.strip()
    dx["pulm"] = np.where(v9, code.str.match(PULM9), code.str.match(PULM10))
    dx["abd"] = np.where(v9, code.str.match(ABD9), code.str.match(ABD10))
    g = dx.groupby("hadm_id")[["pulm", "abd"]].any()
    g.index = g.index.astype("int64")
    c = c.merge(g, left_on="hadm_id", right_index=True, how="left").fillna({"pulm": False, "abd": False})
    c["icd10_era"] = c["hadm_id"].astype(str).isin(dx.loc[~v9, "hadm_id"])
    say(f"with pulmonary code: {c['pulm'].sum():,}; abdominal code: {c['abd'].sum():,}; both: {(c['pulm'] & c['abd']).sum():,}; neither: {(~c['pulm'] & ~c['abd']).sum():,}")
    c = c[c["pulm"] | c["abd"]].reset_index(drop=True)
    c.to_pickle(OUT / "candidates.pkl")
    dx[dx["hadm_id"].astype("int64").isin(c["hadm_id"])][["hadm_id", "icd_code", "icd_version", "seq_num"]].to_pickle(OUT / "dx.pkl")
    win = c.set_index("subject_id")[["intime"]]
    subj = set(c["subject_id"])

    def scan(path, cols, itemids, tcol, name, chunksize=4_000_000):
        t0, parts, n = time.time(), [], 0
        for ch in pd.read_csv(path, usecols=cols, chunksize=chunksize, low_memory=False):
            n += len(ch)
            ch = ch[ch["itemid"].isin(itemids) & ch["subject_id"].isin(subj)] if itemids else ch[ch["subject_id"].isin(subj)]
            if ch.empty:
                continue
            ch[tcol] = pd.to_datetime(ch[tcol], errors="coerce")
            h = (ch[tcol] - ch["subject_id"].map(win["intime"])).dt.total_seconds() / 3600
            parts.append(ch[h.between(-72, 48 if name != "proc" else 24 * 29)])
        d = pd.concat(parts, ignore_index=True)
        d.to_pickle(OUT / f"{name}.pkl")
        say(f"{name}: scanned {n:,} rows, kept {len(d):,} in {time.time() - t0:.0f} s")

    scan(SRC / "icu/procedureevents.csv.gz", ["subject_id", "stay_id", "starttime", "endtime", "itemid", "value"], None, "starttime", "proc")
    scan(SRC / "icu/inputevents.csv.gz", ["subject_id", "stay_id", "starttime", "endtime", "itemid", "amount", "amountuom", "rate", "rateuom",
                                          "ordercategoryname", "secondaryordercategoryname", "ordercategorydescription", "patientweight",
                                          "statusdescription"], None, "starttime", "input")
    scan(SRC / "hosp/prescriptions.csv.gz", ["subject_id", "hadm_id", "starttime", "drug", "route"], None, "starttime", "rx")
    scan(SRC / "hosp/labevents.csv.gz", ["subject_id", "specimen_id", "itemid", "charttime", "value", "valuenum"], set(LAB), "charttime", "lab")
    scan(SRC / "icu/chartevents.csv.gz", ["subject_id", "stay_id", "charttime", "itemid", "value", "valuenum"], set(CHART), "charttime", "chart")
    say(f"done in {(time.time() - t00) / 60:.1f} min; candidates {len(c):,}")


if __name__ == "__main__":
    main()
