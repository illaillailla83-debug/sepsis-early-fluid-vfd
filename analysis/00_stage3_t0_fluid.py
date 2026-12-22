"""Stage 3 (before laboratory data): suspected-infection onset candidates and 24-h intravenous fluid volume.

What it does, per screened patient (base-bundle patient id, linked across exports through 내원식별자):
  1. ICU admission time = first ICU 시작일시 on the index date.
  2. Suspected infection (SAP section 3, item 3, first half): a culture specimen and a systemic antibiotic dose with
     antibiotic <= 72 h after culture or culture <= 24 h after antibiotic; onset = the earlier of the two.
     The earliest onset between ICU admission - 48 h and + 24 h is kept as the T0 candidate.
     The SOFA part of the Sepsis-3 definition needs laboratory data and is NOT applied here.
  3. IV fluid volume (SAP Amendment 1): nursing records with status 'Y' on orders of formulation FLUID given by an
     intravenous route; volume = bags recorded x bag volume (or mL when recorded in mL). Excludes pressure-bag saline,
     sterile water for injection, non-IV routes. Summed over [T0, T0+24h) and [T0, T0+6h), for T0 = onset candidate
     and for T0 = ICU admission.
     Original SAP definition (bags >= 250 mL, no parenteral nutrition) is computed alongside as the sensitivity exposure.

Outputs: data_derived/cohort_t0_fluid.pkl (patient-level, local only) and data_derived/stage3_t0_fluid_summary.txt
(aggregates only). Never prints patient rows.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
SRC = {1: dict(base="1783", misc="1781", drug="1792", nurse="1795"), 2: dict(base="1784", misc="1782", drug="1796", nurse="1799")}
IV_ROUTES = {"IVS", "MIV", "IV", "IV push", "IV infusor"}
ABX_ROUTES = IV_ROUTES | {"P.O", "IM"}
# culture specimens: all antimicrobial-susceptibility results link to specimen codes starting with '2' (checked);
# surveillance / stool / viral codes are left out of the main definition (meaning inferred from the code, to be confirmed)
CULTURE_EXCLUDE = {"2RSC", "2RSV", "2NOR", "2STC", "2STL", "2STT", "2COL", "2COF", "2VEN", "2BIA", "2NSM"}
EXCL_NAME = r"가압|Water for injection|주사용수|증류수"
NUTRITION = r"TPN|Omapone|Smof|Nutriflex|Olimel|Pamisol|amino|Amino|lipid|Lipid|Winuf|Combiflex|Kabiven|Freamine|Hepatamine|Nephr|Glamin|Dipeptiven"
L = []


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def rd(dt, tab, cols):
    return pd.read_csv(glob.glob(str(RAW / f"dt_{dt}_{tab}_*.csv"))[0], dtype=str, encoding="utf-8-sig", usecols=cols)


def one_part(part, s):
    v = rd(s["base"], "내원", ["환자식별자", "내원식별자"]).drop_duplicates("내원식별자").set_index("내원식별자")["환자식별자"]
    icu = rd(s["base"], "중환자실 내원기록", ["환자식별자", "기준시점", "의료기관", "시작일자", "시작일시", "종료일시"])
    icu["start"] = pd.to_datetime(icu["시작일시"], errors="coerce")
    icu["end"] = pd.to_datetime(icu["종료일시"], errors="coerce")
    icu = icu[pd.to_datetime(icu["시작일자"], errors="coerce") == pd.to_datetime(icu["기준시점"], errors="coerce")]
    icu = icu.sort_values("start").drop_duplicates("환자식별자").rename(columns={"환자식별자": "pid"})
    coh = icu[["pid", "의료기관", "start", "end"]].rename(columns={"start": "icu_in", "end": "icu_out", "의료기관": "hospital"}).assign(part=part)

    # cultures
    sp = rd(s["misc"], "검체정보", ["내원식별자", "검체종류코드", "검체채취일시"])
    sp["c4"] = sp["검체종류코드"].str[:4]
    sp = sp[sp["검체종류코드"].str[0] == "2"]
    sp["pid"] = sp["내원식별자"].map(v)
    sp["t"] = pd.to_datetime(sp["검체채취일시"], errors="coerce")
    sp = sp.dropna(subset=["pid", "t"])
    cult_any = sp[["pid", "t"]]
    cult = sp.loc[~sp["c4"].isin(CULTURE_EXCLUDE), ["pid", "t"]]

    # drug orders and their nursing administration records
    dr = rd(s["drug"], "약품", ["약처방식별자", "내원식별자", "상품명", "함량", "함량단위", "제형분류", "ATC 코드", "투여경로"])
    ns = rd(s["nurse"], "간호수행", ["처방식별자", "수행상태코드", "수행실시일시", "실제투여용량", "실제투약단위코드"])
    ns = ns[ns["수행상태코드"].str.startswith("Y^", na=False)]
    ns["t"] = pd.to_datetime(ns["수행실시일시"], errors="coerce")
    ns["act"] = pd.to_numeric(ns["실제투여용량"], errors="coerce")
    dr["pid"] = dr["내원식별자"].map(v)
    adm = ns.merge(dr.dropna(subset=["pid"]), left_on="처방식별자", right_on="약처방식별자")
    adm = adm.dropna(subset=["t"])

    abx = adm[adm["ATC 코드"].fillna("").str.startswith("J01") & adm["투여경로"].isin(ABX_ROUTES)][["pid", "t"]]

    fl = adm[(adm["제형분류"] == "FLUID") & adm["투여경로"].isin(IV_ROUTES) & (adm["함량단위"] == "ml")].copy()
    fl = fl[~fl["상품명"].str.contains(EXCL_NAME, regex=True, na=False)]
    fl["bag"] = pd.to_numeric(fl["함량"], errors="coerce")
    is_ml = fl["실제투약단위코드"] == "ml"
    fl["implausible"] = (~is_ml & (fl["act"] > 10)) | (is_ml & (fl["act"] > 5000))
    fl["ml"] = np.where(is_ml, fl["act"], fl["act"] * fl["bag"])
    fl["nutr"] = fl["상품명"].str.contains(NUTRITION, regex=True, na=False)
    fl["alb"] = fl["상품명"].str.contains("lbumin", na=False)
    fl["orig"] = (~fl["nutr"]) & ((fl["bag"] >= 250) | fl["alb"])
    stats = dict(fluid_rows=len(fl), implausible=int(fl["implausible"].sum()), nutr_rows=int(fl["nutr"].sum()),
                 nutr_names=fl.loc[fl["nutr"], "상품명"].value_counts().head(12).to_dict(),
                 small_rows=int((fl["bag"] < 100).sum()))
    fl = fl[~fl["implausible"]]
    return coh, cult, cult_any, abx, fl[["pid", "t", "ml", "orig", "nutr", "bag", "alb"]], stats


def onset(coh, cult, abx):
    """Earliest suspected-infection onset within ICU admission -48 h .. +24 h."""
    c = cult.sort_values("t").rename(columns={"t": "tc"})
    a = abx.sort_values("t").rename(columns={"t": "ta"})
    c["lo"] = c["tc"] - pd.Timedelta(hours=24)
    m = pd.merge_asof(c.sort_values("lo"), a, left_on="lo", right_on="ta", by="pid", direction="forward")
    m = m[m["ta"].notna() & (m["ta"] <= m["tc"] + pd.Timedelta(hours=72))]
    m["onset"] = m[["tc", "ta"]].min(axis=1)
    m = m.merge(coh[["pid", "icu_in"]], on="pid")
    h = (m["onset"] - m["icu_in"]).dt.total_seconds() / 3600
    w = m[(h >= -48) & (h <= 24)].sort_values("onset").drop_duplicates("pid")
    return w.set_index("pid")[["onset", "tc", "ta"]], m.groupby("pid")["onset"].min()


def window_sum(fl, t0, hours, col=None):
    x = fl.merge(t0.rename("t0"), left_on="pid", right_index=True)
    h = (x["t"] - x["t0"]).dt.total_seconds() / 3600
    x = x[(h >= 0) & (h < hours)]
    if col:
        x = x[x[col]]
    return x.groupby("pid")["ml"].sum()


def q(s):
    s = s.dropna()
    return f"n={len(s):,} median={s.median():.0f} IQR={s.quantile(.25):.0f}-{s.quantile(.75):.0f} p95={s.quantile(.95):.0f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = []
    for part, s in SRC.items():
        coh, cult, cult_any, abx, fl, st = one_part(part, s)
        say(f"\n== part {part}: patients with ICU start on index date={len(coh):,}; hospital={coh['hospital'].value_counts().to_dict()}")
        say(f"culture specimens (main)={len(cult):,} pts={cult['pid'].nunique():,}; any '2' code pts={cult_any['pid'].nunique():,}; antibiotic doses={len(abx):,} pts={abx['pid'].nunique():,}")
        say(f"fluid administration rows={st['fluid_rows']:,}; implausible dropped={st['implausible']}; nutrition rows={st['nutr_rows']:,}; bag<100 mL rows={st['small_rows']:,}")
        say(f"nutrition product names (top): {st['nutr_names']}")
        on, first_any = onset(coh, cult, abx)
        on2, _ = onset(coh, cult_any, abx)
        coh = coh.set_index("pid")
        coh["t0"] = on["onset"]
        coh["t0_culture"] = on["tc"]
        coh["t0_abx"] = on["ta"]
        coh["t0_anycode"] = on2["onset"]
        coh["susp_any_time"] = coh.index.isin(first_any.index)
        for name, t0 in (("on", coh["t0"].dropna()), ("icu", coh["icu_in"].dropna())):
            for hrs in (24, 6):
                coh[f"fl{hrs}_{name}"] = window_sum(fl, t0, hrs).reindex(coh.index)
                coh.loc[t0.index, f"fl{hrs}_{name}"] = coh.loc[t0.index, f"fl{hrs}_{name}"].fillna(0)
            coh[f"fl24orig_{name}"] = window_sum(fl, t0, 24, "orig").reindex(coh.index)
            coh.loc[t0.index, f"fl24orig_{name}"] = coh.loc[t0.index, f"fl24orig_{name}"].fillna(0)
        # pre-ICU completeness: any fluid record between onset and ICU admission among those with onset > 3 h before ICU
        pre = coh[(coh["icu_in"] - coh["t0"]).dt.total_seconds() / 3600 > 3]
        x = fl.merge(pre[["t0", "icu_in"]], left_on="pid", right_index=True)
        has = x[(x["t"] >= x["t0"]) & (x["t"] < x["icu_in"])]["pid"].nunique()
        coh.attrs = {}
        res.append(coh.reset_index())
        say(f"onset > 3 h before ICU admission: {len(pre):,}; of these with any IV fluid record between onset and ICU admission: {has:,} ({has / max(len(pre), 1):.3f})")
    d = pd.concat(res, ignore_index=True)
    d["yr"] = d["icu_in"].dt.year
    d.to_pickle(OUT / "cohort_t0_fluid.pkl")
    say(f"\n== all screened patients: {len(d):,}")
    say(f"suspected infection at any time in the extraction window: {d['susp_any_time'].sum():,} ({d['susp_any_time'].mean():.3f})")
    say(f"T0 candidate (onset within ICU -48 h..+24 h): {d['t0'].notna().sum():,} ({d['t0'].notna().mean():.3f}); with any culture code: {d['t0_anycode'].notna().sum():,}")
    h = (d["t0"] - d["icu_in"]).dt.total_seconds() / 3600
    say(f"onset relative to ICU admission (h): {q(h)}; before ICU={((h < 0).sum()):,}; >3 h before={((h < -3).sum()):,}")
    say(f"onset defined by culture first={((d['t0_culture'] <= d['t0_abx']) & d['t0'].notna()).sum():,}; by antibiotic first={((d['t0_culture'] > d['t0_abx'])).sum():,}")
    say(f"by hospital: {d.groupby('hospital')['t0'].agg(lambda s: s.notna().sum()).to_dict()} of {d['hospital'].value_counts().to_dict()}")
    say(f"by year: {d.groupby('yr')['t0'].agg(lambda s: s.notna().sum()).to_dict()}")
    for c, lab in (("fl24_on", "IV fluid, onset..+24 h (Amendment 1)"), ("fl6_on", "IV fluid, onset..+6 h"), ("fl24orig_on", "original definition, onset..+24 h"),
                   ("fl24_icu", "IV fluid, ICU admission..+24 h (Amendment 1)"), ("fl24orig_icu", "original definition, ICU..+24 h")):
        say(f"{lab} [mL]: {q(d[c])}; zero={(d[c] == 0).sum():,}")
    say("fl24_on by hospital x year (median mL, n):")
    say(d[d["t0"].notna()].groupby(["hospital", "yr"])["fl24_on"].agg(["count", "median"]).round(0).to_string())
    say("fl24_on zero share by hospital x year:")
    say(d[d["t0"].notna()].assign(z=lambda x: x["fl24_on"] == 0).groupby(["hospital", "yr"])["z"].mean().round(3).unstack().to_string())
    (OUT / "stage3_t0_fluid_summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
