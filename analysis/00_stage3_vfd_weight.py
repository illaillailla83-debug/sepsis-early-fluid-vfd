"""Stage 3 (before laboratory data): body weight, respiratory support at T0 and provisional VFD-28.

Inputs: data_derived/cohort_t0_fluid.pkl, data_derived/obs_resp_weight.pkl, base-bundle death tab.
Rules (provisional, fixed before any exposure-outcome analysis):
  - Invasive ventilation record = a 'ventilator 모드' observation whose value is not a non-invasive or home-ventilator mode.
    Ppeak/PEEP without a mode record are operating-room anaesthesia records (median span 2 h) and are not used.
  - Ventilation after T0: invasive records in [T0, T0+28 d]. Liberation time = last invasive record; it counts only if it is
    followed by >= 48 h of observation without an invasive record before day 28.
  - VFD-28 = 0 if in-hospital death within 28 d of T0; 28 if never invasively ventilated; otherwise 28 - ceil(days from T0
    to the last invasive record), floor 0. Reintubation is handled by using the LAST invasive record.
  - Weight = recorded weight closest in time to T0 (plausible range 25-250 kg).
Limitations recorded: death after discharge is unknown (in-hospital deaths only); CPAP mode is ambiguous and is counted as
invasive in the main rule (sensitivity: counted as non-invasive); the extraction window ends at index date + 28 d.
Prints aggregates only. Writes data_derived/cohort_prelim.pkl (patient-level, local only).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
NONINV = r"NIV|NPPV|BiPAP|SNIPPV|NCPAP|S/T|가정용"
L = []


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def vfd(c, rec):
    x = rec.merge(c[["pid", "t0"]], on="pid")
    d = (x["t"] - x["t0"]).dt.total_seconds() / 86400
    x = x[(d >= 0) & (d <= 28)].assign(d=d)
    last = x.groupby("pid")["d"].max()
    first = x.groupby("pid")["d"].min()
    out = pd.DataFrame({"pid": c["pid"].values})
    out["last"] = out["pid"].map(last)
    out["first"] = out["pid"].map(first)
    v = np.where(out["last"].isna(), 28, np.where(out["last"] > 26, 0, 28 - np.ceil(out["last"])))
    return pd.Series(v, index=c.index), out["first"].values, out["last"].values


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    c = pd.read_pickle(OUT / "cohort_t0_fluid.pkl")
    o = pd.read_pickle(OUT / "obs_resp_weight.pkl")

    # weight
    w = o[(o["항목명"] == "몸무게") & o["v"].between(25, 250)][["pid", "t", "v"]].merge(c[["pid", "t0", "icu_in"]], on="pid")
    w["ref"] = w["t0"].fillna(w["icu_in"])
    w["gap"] = (w["t"] - w["ref"]).abs()
    w = w.sort_values("gap").drop_duplicates("pid")
    c["weight"] = c["pid"].map(w.set_index("pid")["v"])
    c["weight_gap_d"] = c["pid"].map(w.set_index("pid")["gap"].dt.total_seconds() / 86400)
    say(f"weight available: {c['weight'].notna().sum():,}/{len(c):,} ({c['weight'].notna().mean():.3f}); median {c['weight'].median():.1f} kg; recorded within 1 d of T0/ICU: {(c['weight_gap_d'] <= 1).mean():.3f}")
    say(f"weight missing by hospital x year:\n{c.assign(m=c['weight'].isna()).groupby(['hospital', 'yr'])['m'].mean().round(3).unstack().to_string()}")
    for col in ("fl24_on", "fl6_on", "fl24orig_on", "fl24_icu"):
        c[col + "_kg"] = c[col] / c["weight"]
        s = c[col + "_kg"].dropna()
        say(f"{col} mL/kg: n={len(s):,} median={s.median():.1f} IQR={s.quantile(.25):.1f}-{s.quantile(.75):.1f}; <30: {(s < 30).mean():.3f}, 30-60: {s.between(30, 60).mean():.3f}, >60: {(s > 60).mean():.3f}")

    # death (in-hospital)
    dth = pd.concat([pd.read_csv(glob.glob(str(RAW / f"dt_{dt}_사망_*.csv"))[0], dtype=str, encoding="utf-8-sig", usecols=["환자식별자", "원내사망일자", "원내사망일시"]) for dt in ("1783", "1784")])
    naive = lambda s: pd.to_datetime(s.str.slice(0, 19), errors="coerce")  # drop any time-zone suffix
    dth["td"] = naive(dth["원내사망일시"]).fillna(naive(dth["원내사망일자"]))
    c["death_t"] = c["pid"].map(dth.dropna(subset=["td"]).sort_values("td").drop_duplicates("환자식별자").set_index("환자식별자")["td"])

    k = c[c["t0"].notna()].copy()
    dd = (k["death_t"] - k["t0"]).dt.total_seconds() / 86400
    k["dead28"] = dd <= 28
    say(f"\nT0 candidates: {len(k):,}; in-hospital death within 28 d of T0: {k['dead28'].sum():,} ({k['dead28'].mean():.3f}); death before T0+24 h: {(dd < 1).sum():,}")

    m = o[o["항목명"] == "ventilator 모드"][["pid", "t", "측정값(텍스트)"]].dropna(subset=["t"])
    non = m["측정값(텍스트)"].str.contains(NONINV, regex=True, na=False)
    cpap = m["측정값(텍스트)"].str.fullmatch("CPAP", na=False)
    for name, rec in (("main", m[~non]), ("cpap_noninv", m[~non & ~cpap])):
        v, first, last = vfd(k, rec)
        v = pd.Series(np.where(k["dead28"], 0, v), index=k.index)
        k[f"vfd28_{name}"] = v
        k[f"imv_first_d_{name}"] = first
        ever = ~np.isnan(last)
        say(f"[{name}] invasive ventilation within 28 d of T0: {ever.sum():,} ({ever.mean():.3f}); started within 24 h: {(first < 1).sum():,}; started after 24 h and by day 7: {((first >= 1) & (first <= 7)).sum():,}")
        say(f"[{name}] VFD-28: median={v.median():.0f} IQR={v.quantile(.25):.0f}-{v.quantile(.75):.0f}; =0: {(v == 0).mean():.3f}; =28: {(v == 28).mean():.3f}; mean={v.mean():.1f} SD={v.std():.1f}")
    say(f"agreement main vs cpap_noninv: identical in {(k['vfd28_main'] == k['vfd28_cpap_noninv']).mean():.3f}")
    say(f"invasive ventilation (main) by hospital x year, share:\n{k.assign(e=k['imv_first_d_main'].notna()).groupby(['hospital', 'yr'])['e'].mean().round(3).unstack().to_string()}")
    # respiratory support at T0 (+-6 h): invasive / NIV / HFNC
    ox = o[(o["임상관찰분류"] == "산소요법") & (o["항목명"] == "방법")][["pid", "t", "측정값(텍스트)"]]
    def near(rec):
        x = rec.merge(k[["pid", "t0"]], on="pid")
        h = (x["t"] - x["t0"]).dt.total_seconds() / 3600
        return set(x.loc[h.between(-6, 6), "pid"])
    inv, niv = near(m[~non]), near(m[non])
    hf = near(ox[ox["측정값(텍스트)"].str.contains("High flow|HFS", na=False)])
    k["resp_t0"] = np.select([k["pid"].isin(inv), k["pid"].isin(niv), k["pid"].isin(hf)], ["invasive", "NIV", "HFNC"], "none/low-flow")
    say(f"respiratory support within T0 +-6 h: {k['resp_t0'].value_counts().to_dict()}")
    c = c.merge(k[["pid", "dead28", "vfd28_main", "vfd28_cpap_noninv", "imv_first_d_main", "resp_t0"]], on="pid", how="left")
    c.to_pickle(OUT / "cohort_prelim.pkl")
    (OUT / "stage3_vfd_weight_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
