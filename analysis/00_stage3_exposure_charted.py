"""Stage 3: primary exposure from nurse-charted intravenous intake (SAP Amendment 2).

Charted IV intake = clinical-observation intake rows for
  - '정맥주입' (all years; the main item before 2023-07-20),
  - '투약오더(I/O)' (introduced 2023-07-20),
  - individually named IV fluids charted under 섭취량 (Plasma solution A, N/S, H/S, half saline, dextrose solutions,
    Volulyte, albumin, mannitol).
Enteral items (경구, 물, Levin tube, gastrostomy, jejunostomy, enteral formulas), irrigation and gastric residual are not
included. Single values outside 0-5,000 mL are dropped as charting errors.
Sums over [T0, T0+24 h) and [T0, T0+6 h) for T0 = suspected-infection onset and T0 = ICU admission.
A patient with a T0 but no charted row in the window is left MISSING (not zero) and reported.

Adds columns to data_derived/cohort_prelim.pkl; prints aggregates only (no outcome-by-exposure output).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_derived"
ENTERAL_OR_OTHER = {"경구", "물", "Levin tube", "Gastrostomy", "Jejunostomy", "엔커버", "하모닐란", "포도당", "Gastric residual", "irrigation 용 주입"}
CHANGE = pd.Timestamp("2023-07-20")
L = []


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    c = pd.read_pickle(OUT / "cohort_prelim.pkl")
    c = c[[x for x in c.columns if not x.startswith("ch")]]
    io = pd.read_pickle(OUT / "obs_io_all.pkl")
    iv = io[((io["임상관찰분류"] == "섭취량") & ~io["항목명"].isin(ENTERAL_OR_OTHER)) | (io["항목명"] == "투약오더(I/O)")]
    n0 = len(iv)
    iv = iv[iv["v"].between(0, 5000) & iv["t"].notna()]
    say(f"charted IV intake rows: {n0:,}; kept after range/time check: {len(iv):,}")
    say(f"items used: {iv['항목명'].value_counts().to_dict()}")
    for t0col, tag in (("t0", "on"), ("icu_in", "icu")):
        x = iv[["pid", "t", "v"]].merge(c[["pid", t0col]].dropna(), on="pid")
        h = (x["t"] - x[t0col]).dt.total_seconds() / 3600
        for hrs in (24, 6):
            s = x[(h >= 0) & (h < hrs)].groupby("pid")["v"].sum()
            c[f"ch{hrs}_{tag}"] = c["pid"].map(s)
            c[f"ch{hrs}_{tag}_kg"] = c[f"ch{hrs}_{tag}"] / c["weight"]
    k = c[c["t0"].notna()]
    say(f"\nT0 candidates {len(k):,}: charted IV intake in onset..+24 h present for {k['ch24_on'].notna().sum():,} ({k['ch24_on'].notna().mean():.3f}); in onset..+6 h for {k['ch6_on'].notna().sum():,}")
    for col in ("ch24_on", "ch6_on", "ch24_icu"):
        s, sk = c[col].dropna(), c[col + "_kg"].dropna()
        say(f"{col}: n={len(s):,} median={s.median():.0f} mL IQR={s.quantile(.25):.0f}-{s.quantile(.75):.0f}; per kg n={len(sk):,} median={sk.median():.1f} IQR={sk.quantile(.25):.1f}-{sk.quantile(.75):.1f}; "
            f"<30: {(sk < 30).mean():.3f}, 30-60: {sk.between(30, 60).mean():.3f}, >60: {(sk > 60).mean():.3f}")
    k = k.assign(era=np.where(k["icu_in"] < CHANGE, "before 2023-07-20", "after"), miss=k["ch24_on"].isna())
    say("onset..+24 h by hospital and charting era (n, missing share, median mL, median mL/kg):")
    say(k.groupby(["hospital", "era"]).agg(n=("pid", "size"), missing=("miss", "mean"), median_ml=("ch24_on", "median"), median_ml_kg=("ch24_on_kg", "median")).round(3).to_string())
    # pre-ICU completeness with charted data
    pre = k[(k["icu_in"] - k["t0"]).dt.total_seconds() / 3600 > 3]
    x = iv[["pid", "t"]].merge(pre[["pid", "t0", "icu_in"]], on="pid")
    has = x[(x["t"] >= x["t0"]) & (x["t"] < x["icu_in"])]["pid"].nunique()
    say(f"onset > 3 h before ICU admission: {len(pre):,}; with any charted IV intake between onset and ICU admission: {has:,} ({has / len(pre):.3f})")
    both = k[["ch24_on", "fl24_on", "fl24orig_on"]].dropna()
    say(f"agreement with order-based volume (n={len(both):,}): Spearman vs Amendment-1 volume {both['ch24_on'].corr(both['fl24_on'], method='spearman'):.3f}; vs original definition {both['ch24_on'].corr(both['fl24orig_on'], method='spearman'):.3f}")
    c.to_pickle(OUT / "cohort_prelim.pkl")
    (OUT / "stage3_exposure_charted_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
