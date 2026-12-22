"""Stage 3: pull the small set of clinical-observation items needed before labs arrive.

Reads the two large 임상관찰 exports in chunks and keeps weight, height, ventilator mode, high-flow oxygen and
oxygen-therapy rows, keyed by the base-bundle patient id (linked through 내원식별자).
Writes data_derived/obs_resp_weight.pkl (patient-level, local only). Prints aggregates only.
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
SRC = {1: ("1794", "1783"), 2: ("1798", "1784")}
KEEP_CAT = {"인공호흡기", "산소요법", "신체계측"}
COLS = ["내원식별자", "측정일시", "항목명", "임상관찰분류", "측정값(텍스트)", "측정값(숫자)", "측정장소"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parts = []
    for part, (dt, base) in SRC.items():
        v = pd.read_csv(glob.glob(str(RAW / f"dt_{base}_내원_*.csv"))[0], dtype=str, encoding="utf-8-sig", usecols=["환자식별자", "내원식별자"])
        vmap = v.drop_duplicates("내원식별자").set_index("내원식별자")["환자식별자"]
        f = glob.glob(str(RAW / f"dt_{dt}_임상관찰_*.csv"))[0]
        cats = {}
        for ch in pd.read_csv(f, dtype=str, encoding="utf-8-sig", usecols=COLS, chunksize=2_000_000):
            for k, n in ch["임상관찰분류"].value_counts().items():
                cats[k] = cats.get(k, 0) + n
            ch = ch[ch["임상관찰분류"].isin(KEEP_CAT)].copy()
            ch["pid"] = ch["내원식별자"].map(vmap)
            ch["part"] = part
            parts.append(ch.dropna(subset=["pid"]))
        print(f"part {part}: categories {dict(sorted(cats.items(), key=lambda x: -x[1]))}", flush=True)
    d = pd.concat(parts, ignore_index=True)
    d["t"] = pd.to_datetime(d["측정일시"], errors="coerce")
    d["v"] = pd.to_numeric(d["측정값(숫자)"], errors="coerce")
    d = d.drop(columns=["측정일시", "측정값(숫자)", "내원식별자"])
    d.to_pickle(OUT / "obs_resp_weight.pkl")
    print(d.groupby(["임상관찰분류", "항목명"]).agg(rows=("v", "size"), pts=("pid", "nunique")).to_string())
    vm = d[d["항목명"].str.contains("ventilator", case=False, na=False)]
    print("ventilator text values:", vm["측정값(텍스트)"].value_counts().head(40).to_dict())


if __name__ == "__main__":
    main()
