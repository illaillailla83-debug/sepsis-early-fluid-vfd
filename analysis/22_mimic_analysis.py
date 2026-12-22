"""MIMIC-IV v3.1 external cohort: practice comparison and exposure-outcome models
(SAP Amendment 4 item 2, addendum 1 and addendum 2).

Written after addendum 2 had been added to the SAP. The model code of 10_primary_analysis.py is reused unchanged (same
spline, proportional-odds model, imputation, Rubin's rules, bootstrap); only data loading and the covariate list differ.

Input (local, outside the project folder; PhysioNet data use agreement): mimic_analysis.pkl and input.pkl in MIMIC.
Output: tables/<prefix>results_*.csv and data_derived/stage22_<prefix>summary.txt. Aggregates only; no patient rows.

Usage: python -P analysis/22_mimic_analysis.py [n_boot_per_imputation] [m] [file prefix, default "mimic_"]
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("primary", HERE / "10_primary_analysis.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)                    # also puts analysis/ on sys.path
from common import contrast, evalue_or, rubin  # noqa: E402

MIMIC = Path("path/to/local_mimic_folder")
ROOT = HERE.parent
OUT, TAB = ROOT / "data_derived", ROOT / "tables"
PREFIX = sys.argv[3] if len(sys.argv) > 3 else "mimic_"
SEED, NBOOT, M = P.SEED, P.NBOOT, P.M
PERIODS = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]
# addendum 2 item 5: non-blood pre-admission items of order category 16
PRE_ITEMS = {226361: "Pre-Admission/Non-ICU Intake", 226364: "OR Crystalloid Intake", 226365: "OR Colloid Intake",
             226375: "PACU Crystalloid Intake", 226376: "PACU Colloid Intake", 226363: "Cath Lab Intake"}
PRE_WINDOW_H = (-6.0, 24.0)

# addendum 2 item 1: covariates of the hospital model that exist in MIMIC-IV
CONT = ["age", "weight", "bmi", "s_resp", "s_coag", "s_liver", "s_cv", "s_cns", "s_renal", "lactate_t0", "mbp_min",
        "hr_max", "rr_max", "temp_max", "pf_min", "creatinine", "bilirubin", "platelet", "albumin", "hb", "wbc",
        "abx_delay_h", "blood_ml_24h"]
BIN = ["male", "hf", "cpd", "ckd_any", "liver", "cancer", "dm", "vaso_any"]
EXTRA = []                                     # covariates added in sensitivity analyses
UNIT_MIN_SHARE = 0.02

P.CONT, P.BIN = CONT, BIN
P.LOGV = ["lactate_t0", "creatinine", "bilirubin", "platelet", "wbc", "blood_ml_24h", "vol24", "vol6", "pre_ml"]
P.VOLS = {"fluid24": "vol24", "fluid6": "vol6"}
P.AUX = ["resp_support", "period", "pre_ml", "vol24", "vol6", "vfd28", "mort28", "mort_hosp"]


def cov_frame(d, dropped, exclude=()):
    Z = d[[c for c in CONT + BIN + EXTRA if c not in dropped and c not in exclude]].astype(float).copy()
    for k in (2, 3, 4):
        Z[f"resp_{k}"] = (d["resp_support"] == k).astype(float)
    for g in range(1, len(PERIODS)):
        Z[f"period_{g}"] = (d["period"] == g).astype(float)
    return Z


P.cov_frame = cov_frame
say = P.say


def load():
    d = pd.read_pickle(MIMIC / "mimic_analysis.pkl").reset_index(drop=True)
    d["pulm"] = d["pulm_src"].astype(int)
    d["resp_support"] = d["resp_t0"].map({"none/low-flow": 0, "HFNC": 2, "NIV": 3, "invasive": 4}).astype(float)
    d["imv_t0"] = (d["resp_t0"] == "invasive").astype(int)
    d["period"] = d["anchor_year_group"].map({g: i for i, g in enumerate(PERIODS)}).astype(float)
    assert d["period"].notna().all() and d["resp_support"].notna().all()
    d["icu_los_h"] = (pd.to_datetime(d["outtime"]) - pd.to_datetime(d["intime"])).dt.total_seconds() / 3600
    for v in BIN + ["shock"]:
        d[v] = d[v].astype(float)
    d["vol24"], d["vol6"], d["vol24_obs"] = d["vol24_icu"], d["vol6_icu"], d["vol24_icu"]
    d["vfd28"], d["mort28"], d["mort_hosp"] = d["vfd28"].astype(float), d["mort28"].astype(float), d["mort_hosp"].astype(float)
    f = d["imv_first_d"]
    d["new_imv_7d"] = np.where(f < 1, np.nan, ((f >= 1) & (f <= 7)).astype(float))   # at risk: not ventilated in first 24 h
    d["norepi0"] = d["norepi_dose"].fillna(0.0)
    share = d["first_careunit"].value_counts(normalize=True)
    keep = [u for u in share.index if share[u] >= UNIT_MIN_SHARE]
    d["unit"] = d["first_careunit"].where(d["first_careunit"].isin(keep), "other")
    units = [u for u in d["unit"].value_counts().index][1:]                            # most frequent unit = reference
    for i, u in enumerate(units):
        d[f"unit_{i}"] = (d["unit"] == u).astype(float)
    d.attrs["unit_cols"] = [f"unit_{i}" for i in range(len(units))]
    d.attrs["unit_names"] = [str(d["unit"].value_counts().index[0])] + [str(u) for u in units]

    inp = pd.read_pickle(MIMIC / "input.pkl")
    inp = inp[inp["subject_id"].isin(set(d["subject_id"])) & (inp["statusdescription"] != "Rewritten")
              & inp["ordercategoryname"].astype(str).str.match(r"^16-") & inp["itemid"].isin(set(PRE_ITEMS))].copy()
    uom = inp["amountuom"].astype(str).str.lower()
    inp["ml"] = np.where(uom == "ml", inp["amount"], np.where(uom == "l", inp["amount"] * 1000, np.nan))
    hi = (pd.to_datetime(inp["starttime"]) - inp["subject_id"].map(d.set_index("subject_id")["intime"])).dt.total_seconds() / 3600
    inp = inp[hi.between(*PRE_WINDOW_H) & inp["ml"].notna()]
    d["pre_ml"] = d["subject_id"].map(inp.groupby("subject_id")["ml"].sum()).fillna(0.0)
    return d


def add_exposures(imps):
    for d in imps:
        d["fluid24_pre"] = (d["vol24"] + d["pre_ml"]) / d["weight"]
        d["fluid24_zero"] = d["vol24_obs"].fillna(0.0) / d["weight"]
    return imps


def practice(imps, df):
    rows = []
    strata = [("overall", "all", lambda d: pd.Series(True, index=d.index))]
    strata += [("septic shock at ICU admission", lab, lambda d, v=v: d["shock_i"] == v) for v, lab in [(1, "yes"), (0, "no")]]
    strata += [("admission period", lab, lambda d, g=g: d["period"] == g) for g, lab in enumerate(PERIODS)]
    excl = ("blood_ml_24h",)
    for expo in ("fluid24", "fluid6"):
        for sname, lev, fn in strata:
            ests, covs, e_raw, c_raw, sp = [], [], [], [], None
            try:
                for d in imps:
                    d = d[fn(d) & d[expo].notna()]
                    sp = P.make_spec(d, expo, False, excl) if sp is None else sp
                    X = np.column_stack([d["pulm"], P.design(d, sp, with_fluid=False)])
                    b, V, _ = P.fit_one("ols", np.log1p(d[expo]).to_numpy(float), X)
                    ests.append(b); covs.append(V)
                    b, V, _ = P.fit_one("ols", d[expo].to_numpy(float), X)
                    e_raw.append(b); c_raw.append(V)
                q, T, _, _ = rubin(ests, covs)
                est, lo, hi, p = contrast(q, T, np.eye(len(q))[0])
                q2, T2, _, _ = rubin(e_raw, c_raw)
                est2, lo2, hi2, _ = contrast(q2, T2, np.eye(len(q2))[0])
            except Exception as e:
                P.NOTES.append(f"FAILED: practice {expo} {sname}={lev}: {e}")
                est = lo = hi = p = est2 = lo2 = hi2 = np.nan
            obs = imps[0][fn(imps[0])]
            raw = df.loc[obs.index]
            med = (raw[P.VOLS[expo]] / raw["weight"]).groupby(raw["source"]).median()
            rows.append(dict(exposure=expo, stratum=sname, level=lev, n=len(obs), median_pulmonary=med.get("pulmonary", np.nan),
                             median_abdominal=med.get("abdominal", np.nan),
                             crude_median_difference=med.get("pulmonary", np.nan) - med.get("abdominal", np.nan),
                             adj_ratio_pulm_vs_abd=np.exp(est), ratio_lo=np.exp(lo), ratio_hi=np.exp(hi), p=p,
                             adj_mean_difference_ml_kg=est2, diff_lo=lo2, diff_hi=hi2))
    pd.DataFrame(rows).to_csv(TAB / f"{PREFIX}results_practice_fluid_by_source.csv", index=False, encoding="utf-8-sig")
    return rows


def save_models():
    res = pd.DataFrame(P.RESULTS)
    res.insert(0, "cohort", "MIMIC-IV v3.1")
    res.to_csv(TAB / f"{PREFIX}results_models.csv", index=False, encoding="utf-8-sig")
    (OUT / f"stage22_{PREFIX}summary.txt").write_text("\n".join(P.LOG + ["NOTE: " + n for n in P.NOTES]), encoding="utf-8")
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t_all = time.time()
    df = load()
    miss = df[CONT].isna().mean()
    P.DROPPED = [v for v in CONT if miss[v] > 0.40]
    q = lambda s: f"{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})"
    say(f"MIMIC-IV n = {len(df)} (pulmonary {int(df['pulm'].sum())}, abdominal {int((1 - df['pulm']).sum())}); "
        f"dropped covariates (>40% missing): {P.DROPPED}; m = {M}; bootstrap per imputation = {NBOOT}; prefix = {PREFIX}")
    say("missing fraction of covariates and exposure: " + str({**miss.round(3).to_dict(), "vol24": round(float(df["vol24"].isna().mean()), 3)}))
    say(f"outcomes: VFD-28 mean {df['vfd28'].mean():.1f} (SD {df['vfd28'].std():.1f}); 28-day death {df['mort28'].mean():.3f}; "
        f"hospital death {df['mort_hosp'].mean():.3f}; new IMV 24h-d7 among at risk: {df['new_imv_7d'].mean():.3f} (n at risk {df['new_imv_7d'].notna().sum()})")
    say("outcomes by source (crude): " + df.groupby("source").agg(vfd_mean=("vfd28", "mean"), vfd_median=("vfd28", "median"),
                                                                  mort28=("mort28", "mean"), mort_hosp=("mort_hosp", "mean")).round(3).to_string())
    for s_, g in df.groupby("source"):
        has = g["pre_ml"] > 0
        say(f"[{s_}] ICU IV volume 0-24 h mL/kg {q((g['vol24'] / g['weight']).dropna())}; no charted IV input {g['vol24'].isna().mean():.3f}; "
            f"ICU stay < 24 h {(g['icu_los_h'] < 24).mean():.3f}; pre-admission entry {has.mean():.3f}, "
            f"mL/kg among those with an entry {q((g.loc[has, 'pre_ml'] / g.loc[has, 'weight']).dropna())}; "
            f"ICU + pre-admission mL/kg {q(((g['vol24'] + g['pre_ml']) / g['weight']).dropna())}")
    say("first care unit (reference first): " + ", ".join(df.attrs["unit_names"]))

    t0 = time.time()
    imps = add_exposures(P.impute(df, M, SEED, P.DROPPED))
    say(f"imputation done in {time.time() - t0:.0f} s")
    cat = pd.cut(imps[0]["fluid24"], [-1, 30, 60, 1e9], labels=["<30", "30-60", ">60"])
    crude = imps[0].assign(cat=cat).groupby(["source", "cat"], observed=True).agg(n=("vfd28", "size"), vfd_mean=("vfd28", "mean"),
                                                                                 mort28=("mort28", "mean"), sofa=("sofa_max", "mean")).round(2)
    crude.to_csv(TAB / f"{PREFIX}results_crude_outcome_by_fluid_category.csv", encoding="utf-8-sig")
    say("crude outcome by fluid category (first imputed data set):\n" + crude.to_string())

    for r in practice(imps, df):
        say(f"practice {r['exposure']} {r['stratum']}={r['level']}: n={r['n']} medians {r['median_pulmonary']:.1f} vs {r['median_abdominal']:.1f}; "
            f"adjusted ratio {r['adj_ratio_pulm_vs_abd']:.3f} ({r['ratio_lo']:.3f}-{r['ratio_hi']:.3f}); "
            f"adjusted difference {r['adj_mean_difference_ml_kg']:.1f} ({r['diff_lo']:.1f} to {r['diff_hi']:.1f}) mL/kg")

    t0 = time.time()
    prim = P.run(imps, "po", "vfd28", "MIMIC-IV primary: VFD-28, proportional odds (IV volume, first 24 ICU hours)")
    say(f"primary model fitted in {time.time() - t0:.0f} s; covariates {prim['rows'][0]['n_covariates']}; converged {prim['rows'][0]['converged']}")
    say(pd.DataFrame(prim["rows"])[["group", "est", "lo", "hi", "p", "p_interaction", "p_any_fluid"]].round(3).to_string(index=False))

    # adjusted mean VFD-28 curves
    sp, f0 = prim["spec"], prim["fits"][0]
    par, Tfull, _, _ = rubin([f.par for f in prim["fits"]], [f.cov_full for f in prim["fits"]])
    draws = np.random.default_rng(SEED).multivariate_normal(par, (Tfull + Tfull.T) / 2, 200)
    grid = np.round(np.linspace(*np.nanpercentile(imps[0]["fluid24"], [5, 95]), 13), 1)
    lv, curve, d0 = f0.levels.astype(float), [], prim["data"][0]
    for s in (1, 0):
        for g in grid:
            X = P.design(d0, sp, fluid=g, pulm=s)
            sims = [float((f0.probs(X, p_) @ lv).mean()) for p_ in draws]
            pt = np.mean([float((f.probs(P.design(d, sp, fluid=g, pulm=s)) @ lv).mean()) for f, d in zip(prim["fits"][:5], prim["data"][:5])])
            curve.append(dict(source="pulmonary" if s else "abdominal", fluid_ml_kg=g, mean_vfd28=pt, lo=np.percentile(sims, 2.5), hi=np.percentile(sims, 97.5)))
    pd.DataFrame(curve).to_csv(TAB / f"{PREFIX}results_curve_vfd28_by_source.csv", index=False, encoding="utf-8-sig")

    # proportional-odds check, secondary outcomes
    for c in (1, 14, 21, 28):
        for d in imps:
            d[f"vfd_ge{c}"] = (d["vfd28"] >= c).astype(float)
        P.safe_run(imps, "logit", f"vfd_ge{c}", f"PO check: logit of VFD-28 >= {c}", analysis="po_check")
    for d in imps:
        d["vfd_surv"] = d["vfd28"].where(d["mort28"] == 0)
    P.safe_run(imps, "logit", "mort28", "Death by day 28 (in hospital)", analysis="secondary")
    P.safe_run(imps, "ols", "vfd_surv", "Hurdle part 2: VFD-28 among day-28 survivors", analysis="hurdle")
    P.safe_run(imps, "logit", "mort_hosp", "Hospital mortality", analysis="secondary")
    P.safe_run(imps, "logit", "new_imv_7d", "New invasive ventilation 24 h-day 7 (logistic)", analysis="secondary")
    P.safe_run(imps, "po", "vfd28", "Exposure 0-6 h (ICU)", expo="fluid6", pts=P.PTS6, analysis="secondary")

    # subgroups (addendum 2 item 7)
    subs = []
    for name, col in [("Septic shock at ICU admission", "shock_i"), ("Invasive ventilation at ICU admission", "imv_t0"),
                      ("Chronic heart failure", "hf"), ("Chronic kidney disease", "ckd_any")]:
        subs += [(name, lab, lambda d, col=col, v=v: d[col] == v) for v, lab in [(1, "yes"), (0, "no")]]
    subs += [("Age", ">= 75", lambda d: d["age"] >= 75), ("Age", "< 75", lambda d: d["age"] < 75)]
    for name, lev, fn in subs:
        P.safe_run(imps, "po", "vfd28", f"{name}: {lev}", mask=fn, analysis="subgroup")

    # sensitivity analyses (addendum 1 item 3; addendum 2 items 2-5 and 7)
    sens = lambda lab, imps_=None, **k: P.safe_run(imps if imps_ is None else imps_, "po", "vfd28", lab, analysis="sensitivity", **k)
    sens("Exposure: ICU volume plus pre-admission lump sum", expo="fluid24_pre")
    sens("Exposure: no charted IV input counted as 0 mL", expo="fluid24_zero")
    sens("ICU stay >= 24 h only", mask=lambda d: d["icu_los_h"] >= 24)
    sens("Excluding patients invasively ventilated at ICU admission", mask=lambda d: d["imv_t0"] == 0)
    sens("ICD-10 era only", mask=lambda d: d["icd10_era"].astype(bool))
    EXTRA[:] = ["norepi0"]
    sens("Additionally adjusted for maximum norepinephrine dose (0 if none)")
    EXTRA[:] = list(df.attrs["unit_cols"])
    sens("Additionally adjusted for first care unit")
    EXTRA[:] = []
    cc = df.dropna(subset=[c for c in CONT + ["vol24"] if c not in P.DROPPED]).copy()
    cc["shock_i"] = ((cc["vaso_any"] == 1) & (cc["lactate_t0"] > 2)).astype(int)
    for k, v in P.VOLS.items():
        cc[k] = cc[v] / cc["weight"]
    sens(f"Complete case (n = {len(cc)})", imps_=[cc])
    save_models()

    t0 = time.time()
    dropped_main = list(P.DROPPED)
    P.DROPPED = [v for v in dropped_main if v not in ("pf_min", "s_resp")]
    imps_pf = add_exposures(P.impute(df, M, SEED + 500, P.DROPPED))
    sens("PaO2/FiO2 and respiratory SOFA retained (multiply imputed)", imps_=imps_pf)
    P.DROPPED = dropped_main
    del imps_pf
    say(f"sensitivity analysis with PaO2/FiO2 retained done in {time.time() - t0:.0f} s")

    ev = []
    for r in P.RESULTS:
        if r["analysis"] == "primary" and r["group"] in ("pulmonary", "abdominal"):
            a, b = evalue_or(r["est"], r["lo"], r["hi"], common=True)
            ev.append(dict(label=r["label"], group=r["group"], odds_ratio=r["est"], lo=r["lo"], hi=r["hi"], evalue_point=a, evalue_ci=b))
    pd.DataFrame(ev).to_csv(TAB / f"{PREFIX}results_evalues.csv", index=False, encoding="utf-8-sig")
    res = save_models()
    show = res[res["analysis"].isin(["secondary", "hurdle", "po_check", "sensitivity", "subgroup"])]
    say(show[["analysis", "label", "group", "est", "lo", "hi", "p_interaction", "n"]].round(3).to_string(index=False))

    # equivalence (longest step; everything above is already on disk)
    eq_rows, eq_means = P.equivalence(prim, NBOOT, tag="mimic primary")
    e = eq_rows[0]
    say(f"EQUIVALENCE (margin +/-2 d): Delta {e['estimate']:.2f} d; 90% CI {e['lo90']:.2f} to {e['hi90']:.2f}; 95% CI {e['lo95']:.2f} to {e['hi95']:.2f}; verdict: {e['verdict']}")
    for r in eq_rows:
        if r["quantity"].startswith("VFD"):
            say(f"  {r['quantity']}: {r['estimate']:.2f} (95% CI {r['lo95']:.2f} to {r['hi95']:.2f})")
    pd.DataFrame(eq_rows).to_csv(TAB / f"{PREFIX}results_equivalence.csv", index=False, encoding="utf-8-sig")
    eq_means.to_csv(TAB / f"{PREFIX}results_equivalence_adjusted_means.csv", index=False, encoding="utf-8-sig")
    for n_ in P.NOTES:
        say("NOTE: " + n_)
    say(f"total run time {time.time() - t_all:.0f} s")
    save_models()


if __name__ == "__main__":
    main()
