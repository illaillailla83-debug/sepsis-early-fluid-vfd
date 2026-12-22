"""Hospital cohort with the exposure anchored at ICU admission: the displays needed to set the pre-specified sensitivity
analysis ("charted intake in the first 24 ICU hours") beside the MIMIC-IV analysis, whose exposure can only be anchored at
ICU admission (SAP Amendment 4 item 2: "the two are shown side by side").

Written AFTER all hospital results and the MIMIC-IV model results were known. What is and is not
pre-specified:
  * The model is the sensitivity analysis already stored in tables/results_models.csv. It is refitted here from the same
    imputations (same seed); the script stops if the estimates are not identical to the stored ones.
  * NOT pre-specified, added for comparability with MIMIC-IV, reported whatever they show and labelled post hoc in the paper:
      (a) adjusted mean VFD-28 curve of that model (a display of the same fit);
      (b) the contrast Delta of that model by g-computation with the same bootstrap as the primary analysis;
      (c) practice comparison (pulmonary vs intra-abdominal) for the volume charted in the first 24 ICU hours;
      (d) crude description: time from sepsis onset to ICU admission, the two exposure windows side by side.

Usage: python -P -X utf8 analysis/24_hospital_icu_anchor_display.py [n_boot_per_imputation] [m] [file prefix, default ""]
Outputs (aggregates only): tables/<prefix>posthoc_icuanchor_*.csv, data_derived/stage24_<prefix>summary.txt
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
_spec.loader.exec_module(P)
from common import contrast, rubin  # noqa: E402

ROOT = HERE.parent
OUT, TAB = ROOT / "data_derived", ROOT / "tables"
LABEL = "Exposure: charted intake in first 24 ICU hours (T0 = ICU admission, exposure only)"
EXPO = "fluid24_icu"
PREFIX = sys.argv[3] if len(sys.argv) > 3 else ""
say = P.say


def qi(s):
    s = s.dropna()
    return f"{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})"


def practice_icu(imps, df):
    rows = []
    strata = [("overall", "all", lambda d: pd.Series(True, index=d.index))]
    strata += [("hospital", h, lambda d, v=v: d["hosp2"] == v) for v, h in [(0, "Mokdong"), (1, "Seoul")]]
    strata += [("septic shock at T0", lab, lambda d, v=v: d["shock_i"] == v) for v, lab in [(1, "yes"), (0, "no")]]
    for sname, lev, fn in strata:
        ests, covs, e_raw, c_raw, sp = [], [], [], [], None
        for d in imps:
            d = d[fn(d) & d[EXPO].notna()]
            sp = P.make_spec(d, EXPO, False, ("blood_ml_24h",)) if sp is None else sp
            X = np.column_stack([d["pulm"], P.design(d, sp, with_fluid=False)])
            b, V, _ = P.fit_one("ols", np.log1p(d[EXPO]).to_numpy(float), X)
            ests.append(b); covs.append(V)
            b, V, _ = P.fit_one("ols", d[EXPO].to_numpy(float), X)
            e_raw.append(b); c_raw.append(V)
        q, T, _, _ = rubin(ests, covs)
        est, lo, hi, p = contrast(q, T, np.eye(len(q))[0])
        q2, T2, _, _ = rubin(e_raw, c_raw)
        est2, lo2, hi2, _ = contrast(q2, T2, np.eye(len(q2))[0])
        raw = df.loc[imps[0][fn(imps[0])].index]
        x = raw["vol24_icu"] / raw["weight"]
        g = {s: x[raw["source"] == s].dropna() for s in ("pulmonary", "abdominal")}
        rows.append(dict(exposure=EXPO, stratum=sname, level=lev, n=len(raw),
                         median_pulmonary=g["pulmonary"].median(), q1_pulmonary=g["pulmonary"].quantile(.25), q3_pulmonary=g["pulmonary"].quantile(.75),
                         median_abdominal=g["abdominal"].median(), q1_abdominal=g["abdominal"].quantile(.25), q3_abdominal=g["abdominal"].quantile(.75),
                         adj_ratio_pulm_vs_abd=np.exp(est), ratio_lo=np.exp(lo), ratio_hi=np.exp(hi), p=p,
                         adj_mean_difference_ml_kg=est2, diff_lo=lo2, diff_hi=hi2))
        say(f"practice {EXPO} {sname}={lev}: n={len(raw)} medians {g['pulmonary'].median():.1f} vs {g['abdominal'].median():.1f}; "
            f"adjusted ratio {np.exp(est):.3f} ({np.exp(lo):.3f}-{np.exp(hi):.3f}); adjusted difference {est2:.1f} ({lo2:.1f} to {hi2:.1f}) mL/kg")
    pd.DataFrame(rows).to_csv(TAB / f"{PREFIX}posthoc_icuanchor_practice.csv", index=False, encoding="utf-8-sig")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t_all = time.time()
    df = P.load()
    miss = df[P.CONT].isna().mean()
    P.DROPPED = [v for v in P.CONT if miss[v] > 0.40]
    say(f"hospital cohort n = {len(df)}; dropped covariates {P.DROPPED}; m = {P.M}; bootstrap per imputation = {P.NBOOT}")

    # (d) crude description (observed data, no imputation)
    lead = (pd.to_datetime(df["icu_in"]) - pd.to_datetime(df["t0"])).dt.total_seconds() / 3600   # > 0: onset before ICU admission
    desc = []
    for s_, g in [("all", df)] + list(df.groupby("source")):
        h = lead.loc[g.index]
        on, icu = g["vol24"] / g["weight"], g["vol24_icu"] / g["weight"]
        both = on.notna() & icu.notna()
        desc.append(dict(source=s_, n=len(g), onset_to_icu_h_median=h.median(), onset_to_icu_h_q1=h.quantile(.25), onset_to_icu_h_q3=h.quantile(.75),
                         onset_before_icu_share=float((h > 0).mean()), onset_3h_or_more_before_icu_share=float((h >= 3).mean()),
                         onset_12h_or_more_before_icu_share=float((h >= 12).mean()),
                         onset_window_ml_kg=qi(on), icu_window_ml_kg=qi(icu), icu_window_missing_share=float(icu.isna().mean()),
                         onset_window_missing_share=float(on.isna().mean()),
                         spearman_onset_vs_icu_window=float(on[both].corr(icu[both], method="spearman"))))
        say(f"[{s_}] n={len(g)}; onset to ICU admission h {h.median():.1f} ({h.quantile(.25):.1f} to {h.quantile(.75):.1f}); onset before ICU admission "
            f"{(h > 0).mean():.3f}; >= 3 h before {(h >= 3).mean():.3f}; >= 12 h before {(h >= 12).mean():.3f}; onset-window mL/kg {qi(on)}; "
            f"ICU-window mL/kg {qi(icu)}; Spearman {on[both].corr(icu[both], method='spearman'):.2f}")
    pd.DataFrame(desc).to_csv(TAB / f"{PREFIX}posthoc_icuanchor_description.csv", index=False, encoding="utf-8-sig")

    t0 = time.time()
    imps = P.impute(df, P.M, P.SEED, P.DROPPED)
    say(f"imputation done in {time.time() - t0:.0f} s")

    # refit of the stored sensitivity model; must reproduce the stored estimates
    res = P.run(imps, "po", "vfd28", LABEL, expo=EXPO, analysis="sensitivity")
    new = pd.DataFrame(res["rows"]).set_index("group")
    old = pd.read_csv(TAB / "results_models.csv")
    old = old[old["label"] == LABEL].set_index("group")
    assert len(old) == 3, "stored sensitivity model not found"
    for g in (new.index if P.M == int(old["m"].iloc[0]) else []):      # a test run with fewer imputations cannot be compared
        assert np.allclose(new.loc[g, ["est", "lo", "hi"]].to_numpy(float), old.loc[g, ["est", "lo", "hi"]].to_numpy(float), rtol=1e-6), \
            f"refit differs from stored result for {g}"
    say("refit of the ICU-anchored sensitivity model reproduces the stored estimates:")
    say(new[["est", "lo", "hi", "p", "p_interaction", "p_any_fluid", "n", "n_covariates"]].round(3).to_string())

    # (a) adjusted mean VFD-28 curve (same construction as the primary curve)
    sp, f0 = res["spec"], res["fits"][0]
    par, Tfull, _, _ = rubin([f.par for f in res["fits"]], [f.cov_full for f in res["fits"]])
    draws = np.random.default_rng(P.SEED).multivariate_normal(par, (Tfull + Tfull.T) / 2, 200)
    grid = np.round(np.linspace(*np.nanpercentile(imps[0][EXPO], [5, 95]), 13), 1)
    lv, curve, d0 = f0.levels.astype(float), [], res["data"][0]
    for s in (1, 0):
        for g in grid:
            X = P.design(d0, sp, fluid=g, pulm=s)
            sims = [float((f0.probs(X, p_) @ lv).mean()) for p_ in draws]
            pt = np.mean([float((f.probs(P.design(d, sp, fluid=g, pulm=s)) @ lv).mean()) for f, d in zip(res["fits"][:5], res["data"][:5])])
            curve.append(dict(source="pulmonary" if s else "abdominal", fluid_ml_kg=g, mean_vfd28=pt, lo=np.percentile(sims, 2.5), hi=np.percentile(sims, 97.5)))
    pd.DataFrame(curve).to_csv(TAB / f"{PREFIX}posthoc_icuanchor_curve_vfd28_by_source.csv", index=False, encoding="utf-8-sig")
    say(f"curve written; exposure percentiles 5/35/65/95 (knots): {np.round(sp['knots'], 1).tolist()}")

    # (c) practice comparison for the ICU-anchored volume
    practice_icu(imps, df)

    # (b) Delta with the same bootstrap as the primary analysis
    eq_rows, eq_means = P.equivalence(res, P.NBOOT, tag="hospital, exposure anchored at ICU admission (post hoc)")
    pd.DataFrame(eq_rows).to_csv(TAB / f"{PREFIX}posthoc_icuanchor_equivalence.csv", index=False, encoding="utf-8-sig")
    eq_means.to_csv(TAB / f"{PREFIX}posthoc_icuanchor_equivalence_adjusted_means.csv", index=False, encoding="utf-8-sig")
    e = eq_rows[0]
    say(f"Delta (ICU-anchored exposure, margin +/-2 d): {e['estimate']:.2f} d; 90% CI {e['lo90']:.2f} to {e['hi90']:.2f}; 95% CI {e['lo95']:.2f} to {e['hi95']:.2f}; verdict: {e['verdict']}")
    for r in eq_rows:
        if r["quantity"].startswith("VFD"):
            say(f"  {r['quantity']}: {r['estimate']:.2f} (95% CI {r['lo95']:.2f} to {r['hi95']:.2f})")
    say(eq_means.round(2).to_string(index=False))
    for n_ in P.NOTES:
        say("NOTE: " + n_)
    say(f"total run time {time.time() - t_all:.0f} s")
    (OUT / f"stage24_{PREFIX}summary.txt").write_text("\n".join(P.LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
