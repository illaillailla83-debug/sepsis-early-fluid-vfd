"""Exposure-outcome analyses on the real hospital cohort (SAP section 8; Amendments 1-4).

Run only after SAP Amendment 4 was written. Input: data_derived/analysis_baseline.pkl (eligible cohort,
one row per patient). Output: tables/results_*.csv (aggregates only) and data_derived/stage10_summary.txt.
Prints aggregates only. Patient-level data never leave this machine.

Usage: python -P analysis/10_primary_analysis.py [n_boot_per_imputation] [m]
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import POFit, contrast, evalue_or, rcs, rubin, verdict, wald_mi  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT, TAB = ROOT / "data_derived", ROOT / "tables"
SEED = 20261209
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 100
M = int(sys.argv[2]) if len(sys.argv) > 2 else 20
KNOT_PCTL = (5, 35, 65, 95)
PTS24, PTS6 = (30.0, 60.0), (10.0, 20.0)

SOFA = ["s_resp", "s_coag", "s_liver", "s_cv", "s_cns", "s_renal"]
CONT = ["age", "weight", "bmi", "charlson", *SOFA, "lactate_t0", "mbp_min", "norepi_dose", "hr_max", "rr_max", "temp_max",
        "pf_min", "creatinine", "bilirubin", "platelet", "albumin", "hb", "wbc", "crp", "abx_delay_h", "blood_ml_24h"]
BIN = ["male", "hf", "cpd", "ckd_any", "liver", "cancer", "dm", "vaso_any", "source_control_12h", "surgery_24h"]
LOGV = ["lactate_t0", "creatinine", "bilirubin", "platelet", "wbc", "crp", "blood_ml_24h",
        "vol24", "vol6", "vol24_icu", "vol24_ord", "vol24_orig"]
VOLS = {"fluid24": "vol24", "fluid6": "vol6", "fluid24_icu": "vol24_icu", "fluid24_ord": "vol24_ord", "fluid24_orig": "vol24_orig"}
AUX = ["resp_support", "route_ward", "route_OR", "hosp2", "year", *VOLS.values(), "vfd28", "mort28", "mort_hosp"]
YEARS = list(range(2020, 2027))
RESULTS, NOTES, LOG = [], [], []


def say(s=""):
    LOG.append(str(s))
    print(s, flush=True)


def load():
    d = pd.read_pickle(OUT / "analysis_baseline.pkl").reset_index(drop=True)
    d["pulm"] = (d["source"] == "pulmonary").astype(int)
    d["hosp2"] = (d["hospital"] == "서울병원").astype(int)
    d["year"] = d["yr"].astype(int)
    d["route_ward"], d["route_OR"] = (d["route"] == "ward").astype(int), (d["route"] == "OR").astype(int)
    d["resp_support"] = d["resp_t0"].map({"none/low-flow": 0, "HFNC": 2, "NIV": 3, "invasive": 4}).astype(float)
    d["imv_t0"] = (d["resp_t0"] == "invasive").astype(int)
    d["hf"], d["cpd"], d["dm"] = d["cc_chf"], d["cc_cpd"], d[["cc_dm", "cc_dm_cc"]].max(axis=1)
    d["ckd_any"] = d[["ckd", "cc_renal"]].astype(float).max(axis=1)
    d["liver"] = d[["cc_liver_mild", "cc_liver_severe"]].max(axis=1)
    d["cancer"] = d[["cc_cancer", "cc_metastatic"]].max(axis=1)
    for v in BIN + ["shock"]:
        d[v] = d[v].astype(float)
    # volumes in mL (per-kg exposure is computed after imputation of weight; Amendment 4 item 4)
    d["vol24"], d["vol6"], d["vol24_icu"] = d["ch24_on"], d["ch6_on"], d["ch24_icu"]
    d["vol24_ord"], d["vol24_orig"] = d["fl24_on"], d["fl24orig_on"]
    d["vfd28"] = d["vfd28_main"].astype(float)
    d["vfd28_cpap"] = d["vfd28_cpap_noninv"].astype(float)
    d["mort28"] = d["dead28"].astype(float)
    d["mort_hosp"] = (d["death_t"].notna() & (d["death_t"] <= d["adm_out"] + pd.Timedelta(days=1))).astype(float)
    f = d["imv_first_d_main"]
    d["new_imv_7d"] = np.where(f < 1, np.nan, ((f >= 1) & (f <= 7)).astype(float))   # at risk: not ventilated in first 24 h
    return d


def impute(df, m, seed, dropped):
    use = [v for v in CONT + BIN + AUX if v not in dropped and df[v].notna().any()]
    Mx = df[use].astype(float)
    for v in set(LOGV) & set(use):
        Mx[v] = np.log1p(Mx[v])
    out = []
    for i in range(m):
        d = df.copy()
        for s in (0, 1):
            idx = (df["pulm"] == s).to_numpy()
            sub = Mx[idx]
            cols = [c for c in use if sub[c].notna().any() and sub[c].nunique() > 1]
            imp = IterativeImputer(sample_posterior=True, max_iter=5, random_state=seed + 2 * i + s,
                                   min_value=sub[cols].min().to_numpy(), max_value=sub[cols].max().to_numpy())
            filled = pd.DataFrame(imp.fit_transform(sub[cols]), columns=cols, index=sub.index)
            for v in set(LOGV) & set(cols):
                filled[v] = np.expm1(filled[v])
            d.loc[idx, cols] = filled.where(df.loc[idx, cols].isna(), df.loc[idx, cols])
        for v in SOFA:
            d[v] = d[v].round().clip(0, 4)
        d["shock_i"] = ((d["vaso_any"] == 1) & (d["lactate_t0"] > 2)).astype(int)
        for k, v in VOLS.items():
            d[k] = d[v] / d["weight"]
        ibw = np.where(d["male"] == 1, 50.0, 45.5) + 0.91 * (d["height"] - 152.4)
        d["fluid24_ibw"] = d["vol24"] / pd.Series(ibw, index=d.index).clip(lower=30)
        out.append(d)
    return out


def cov_frame(d, dropped, exclude=()):
    Z = d[[c for c in CONT + BIN if c not in dropped and c not in exclude]].astype(float).copy()
    Z["hosp2"], Z["route_ward"], Z["route_OR"] = d["hosp2"], d["route_ward"], d["route_OR"]
    for k in (2, 3, 4):
        Z[f"resp_{k}"] = (d["resp_support"] == k).astype(float)
    for y in YEARS:
        Z[f"year_{y}"] = (d["year"] == y).astype(float)
    return Z


def make_spec(d0, expo, by_source, exclude=()):
    knots = np.nanpercentile(d0[expo].to_numpy(float), KNOT_PCTL)
    scale = rcs(d0[expo], knots).std(0)
    Z = cov_frame(d0, DROPPED, exclude)
    mu, sd = Z.mean(), Z.std()
    cols = [c for c in Z if sd[c] > 1e-8]
    R = np.abs(np.diag(np.linalg.qr(((Z[cols] - mu[cols]) / sd[cols]).to_numpy(), mode="r")))
    cols = [c for c, r in zip(cols, R) if r > 1e-6 * R.max()]
    return dict(expo=expo, knots=knots, scale=scale, cols=cols, mu=mu[cols], sd=sd[cols], by_source=by_source, exclude=exclude)


def design(d, sp, fluid=None, pulm=None, with_fluid=True):
    Z = ((cov_frame(d, DROPPED, sp["exclude"])[sp["cols"]] - sp["mu"]) / sp["sd"]).to_numpy()
    if not with_fluid:
        return Z
    x = d[sp["expo"]].to_numpy(float) if fluid is None else np.full(len(d), float(fluid))
    B = rcs(x, sp["knots"]) / sp["scale"]
    if not sp["by_source"]:
        return np.column_stack([B, Z])
    s = (d["pulm"].to_numpy(float) if pulm is None else np.full(len(d), float(pulm)))[:, None]
    return np.column_stack([B, s, B * s, Z])


def fit_one(kind, y, X, w=None, start=None):
    if kind == "po":
        f = POFit(y, X, w, start=start)
        return f.beta, f.cov, f
    Xc = np.column_stack([X, np.ones(len(X))])
    if kind == "logit":
        f = sm.GLM(y, Xc, family=sm.families.Binomial()).fit(cov_type="HC0", maxiter=200)
    else:
        f = sm.OLS(y, Xc).fit(cov_type="HC1")
    return np.asarray(f.params), np.asarray(f.cov_params()), f


def run(imps, kind, outcome, label, expo="fluid24", pts=PTS24, by_source=True, mask=None, analysis="primary", exclude=()):
    data = [d[mask(d)] if mask is not None else d for d in imps]
    data = [d[d[outcome].notna() & d[expo].notna()] for d in data]
    sp = make_spec(data[0], expo, by_source, exclude)
    ests, covs, fits, start = [], [], [], None
    for d in data:
        b, V, f = fit_one(kind, d[outcome].to_numpy(float), design(d, sp), start=start)
        start = f.par if kind == "po" else None
        ests.append(b); covs.append(V); fits.append(f)
    q, T, _, _ = rubin(ests, covs)
    dB = (rcs([pts[1]], sp["knots"]) - rcs([pts[0]], sp["knots"]))[0] / sp["scale"]
    L = (lambda a, b_: np.concatenate([a, [0.0], b_, np.zeros(len(q) - 7)])) if by_source else (lambda a, b_: np.concatenate([a, np.zeros(len(q) - 3)]))
    z3 = np.zeros(3)
    cons = {"abdominal": L(dB, z3), "pulmonary": L(dB, dB), "ratio pulmonary/abdominal": L(z3, dB)} if by_source else {"all": L(dB, z3)}
    p_int = wald_mi(ests, covs, [4, 5, 6])[3] if by_source else np.nan
    p_fluid = wald_mi(ests, covs, [0, 1, 2, 4, 5, 6] if by_source else [0, 1, 2])[3]
    tr = (lambda v: v) if kind == "ols" else np.exp
    rows = []
    for g, Lg in cons.items():
        est, lo, hi, p = contrast(q, T, Lg)
        _, lo90, hi90, _ = contrast(q, T, Lg, level=0.90)
        rows.append(dict(analysis=analysis, label=label, outcome=outcome, model=kind, exposure=expo, group=g,
                         contrast=f"{pts[1]:g} vs {pts[0]:g} mL/kg", measure="mean difference" if kind == "ols" else "odds ratio",
                         est=tr(est), lo=tr(lo), hi=tr(hi), lo90=tr(lo90), hi90=tr(hi90), p=p, p_interaction=p_int, p_any_fluid=p_fluid,
                         n=len(data[0]), n_pulm=int(data[0]["pulm"].sum()), m=len(data), n_covariates=len(sp["cols"]),
                         converged=all(getattr(f, "converged", True) for f in fits)))
    RESULTS.extend(rows)
    return dict(rows=rows, spec=sp, ests=ests, covs=covs, fits=fits, data=data)


def safe_run(*a, **k):
    try:
        return run(*a, **k)
    except Exception as e:
        NOTES.append(f"FAILED: {k.get('analysis')} / {a[3]}: {type(e).__name__}: {e}")
        return None


def gcomp(fit, mats, pts):
    lv = fit.levels.astype(float)
    m = {k: float((fit.probs(X) @ lv).mean()) for k, X in mats.items()}
    m["delta"] = (m[1, pts[1]] - m[1, pts[0]]) - (m[0, pts[1]] - m[0, pts[0]])
    m["d_pulm"], m["d_abd"] = m[1, pts[1]] - m[1, pts[0]], m[0, pts[1]] - m[0, pts[0]]
    return m


def equivalence(res, nboot, pts=PTS24, tag="primary"):
    rng = np.random.default_rng(SEED)
    sp = res["spec"]
    point, boot = [], []
    t0 = time.time()
    for d, f in zip(res["data"], res["fits"]):
        mats = {(s, g): design(d, sp, fluid=g, pulm=s) for s in (0, 1) for g in pts}
        point.append(gcomp(f, mats, pts))
        X, y, n = design(d, sp), d["vfd28"].to_numpy(float), len(d)
        for _ in range(nboot):
            i = rng.integers(0, n, n)
            fb = POFit(y[i], X[i], start=f.par, cov=False)
            g = gcomp(fb, {k: Mx[i] for k, Mx in mats.items()}, pts)
            boot.append([g["delta"], g["d_pulm"], g["d_abd"]])
    pt = pd.DataFrame(point).mean()
    boot = np.array(boot)
    rows = []
    for j, (nm, key) in enumerate([("Delta (pulmonary minus abdominal)", "delta"), ("VFD at 60 minus 30 mL/kg, pulmonary", "d_pulm"),
                                   ("VFD at 60 minus 30 mL/kg, abdominal", "d_abd")]):
        ci90, ci95 = np.percentile(boot[:, j], [5, 95]), np.percentile(boot[:, j], [2.5, 97.5])
        for margin in ((2.0, 1.0, 3.0) if key == "delta" else (np.nan,)):
            v = verdict(ci90, ci95, margin)[0] if key == "delta" else ""
            rows.append(dict(analysis=tag, quantity=nm, estimate=pt[key], lo90=ci90[0], hi90=ci90[1], lo95=ci95[0], hi95=ci95[1],
                             margin_days=margin, prespecified_margin=margin == 2.0, verdict=v, boot_se=boot[:, j].std(ddof=1),
                             n_boot_total=len(boot), method=f"g-computation from PO model; bootstrap {nboot} x {len(res['data'])} imputations, pooled percentile"))
    means = pd.DataFrame([dict(analysis=tag, source="pulmonary" if s else "abdominal", fluid_ml_kg=g, adjusted_mean_vfd28=pt[(s, g)])
                          for s in (1, 0) for g in pts])
    say(f"  bootstrap {len(boot)} fits in {time.time() - t0:.0f} s")
    return rows, means


def practice(imps, df):
    rows = []
    strata = [("overall", "all", lambda d: pd.Series(True, index=d.index))]
    strata += [("hospital", h, lambda d, v=v: d["hosp2"] == v) for v, h in [(0, "Mokdong"), (1, "Seoul")]]
    strata += [("year", int(y), lambda d, y=y: d["year"] == y) for y in sorted(df["year"].unique())]
    strata += [("septic shock at T0", lab, lambda d, v=v: d["shock_i"] == v) for v, lab in [(1, "yes"), (0, "no")]]
    excl = ("blood_ml_24h",)
    for expo in ("fluid24", "fluid6"):
        for sname, lev, fn in strata:
            ests, covs, e_raw, c_raw, sp = [], [], [], [], None
            try:
                for d in imps:
                    d = d[fn(d) & d[expo].notna()]
                    sp = make_spec(d, expo, False, excl) if sp is None else sp
                    X = np.column_stack([d["pulm"], design(d, sp, with_fluid=False)])
                    b, V, _ = fit_one("ols", np.log1p(d[expo]).to_numpy(float), X)
                    ests.append(b); covs.append(V)
                    b, V, _ = fit_one("ols", d[expo].to_numpy(float), X)
                    e_raw.append(b); c_raw.append(V)
                q, T, _, _ = rubin(ests, covs)
                est, lo, hi, p = contrast(q, T, np.eye(len(q))[0])
                q2, T2, _, _ = rubin(e_raw, c_raw)
                est2, lo2, hi2, _ = contrast(q2, T2, np.eye(len(q2))[0])
            except Exception as e:
                NOTES.append(f"FAILED: practice {expo} {sname}={lev}: {e}")
                est = lo = hi = p = est2 = lo2 = hi2 = np.nan
            obs = imps[0][fn(imps[0])]
            raw = df.loc[obs.index]
            med = (raw[VOLS[expo]] / raw["weight"]).groupby(raw["source"]).median()
            rows.append(dict(exposure=expo, stratum=sname, level=lev, n=len(obs), median_pulmonary=med.get("pulmonary", np.nan),
                             median_abdominal=med.get("abdominal", np.nan),
                             crude_median_difference=med.get("pulmonary", np.nan) - med.get("abdominal", np.nan),
                             adj_ratio_pulm_vs_abd=np.exp(est), ratio_lo=np.exp(lo), ratio_hi=np.exp(hi), p=p,
                             adj_mean_difference_ml_kg=est2, diff_lo=lo2, diff_hi=hi2))
    pd.DataFrame(rows).to_csv(TAB / "results_practice_fluid_by_source.csv", index=False, encoding="utf-8-sig")
    return rows


def main():
    global DROPPED
    sys.stdout.reconfigure(encoding="utf-8")
    df = load()
    miss = df[CONT].isna().mean()
    DROPPED = [v for v in CONT if miss[v] > 0.40]
    say(f"n = {len(df)} (pulmonary {int(df['pulm'].sum())}, abdominal {int((1 - df['pulm']).sum())}); dropped covariates (>40% missing): {DROPPED}; m = {M}; bootstrap per imputation = {NBOOT}")
    say(f"outcomes: VFD-28 mean {df['vfd28'].mean():.1f} (SD {df['vfd28'].std():.1f}); 28-day death {df['mort28'].mean():.3f}; hospital death {df['mort_hosp'].mean():.3f}; "
        f"new IMV 24h-d7 among at risk: {df['new_imv_7d'].mean():.3f} (n at risk {df['new_imv_7d'].notna().sum()})")
    say("outcomes by source (crude): " + df.groupby("source").agg(vfd_mean=("vfd28", "mean"), vfd_median=("vfd28", "median"),
                                                                  mort28=("mort28", "mean"), mort_hosp=("mort_hosp", "mean")).round(3).to_string())
    t0 = time.time()
    imps = impute(df, M, SEED, DROPPED)
    say(f"imputation done in {time.time() - t0:.0f} s")
    cat = pd.cut(imps[0]["fluid24"], [-1, 30, 60, 1e9], labels=["<30", "30-60", ">60"])
    crude = imps[0].assign(cat=cat).groupby(["source", "cat"], observed=True).agg(n=("vfd28", "size"), vfd_mean=("vfd28", "mean"),
                                                                                 mort28=("mort28", "mean"), sofa=("sofa_max", "mean")).round(2)
    crude.to_csv(TAB / "results_crude_outcome_by_fluid_category.csv", encoding="utf-8-sig")
    say("crude outcome by fluid category (first imputed data set):\n" + crude.to_string())

    pr = practice(imps, df)
    for r in pr:
        if r["stratum"] in ("overall", "hospital", "septic shock at T0"):
            say(f"practice {r['exposure']} {r['stratum']}={r['level']}: n={r['n']} medians {r['median_pulmonary']:.1f} vs {r['median_abdominal']:.1f}; "
                f"adjusted ratio {r['adj_ratio_pulm_vs_abd']:.3f} ({r['ratio_lo']:.3f}-{r['ratio_hi']:.3f}); adjusted difference {r['adj_mean_difference_ml_kg']:.1f} ({r['diff_lo']:.1f} to {r['diff_hi']:.1f}) mL/kg")

    t0 = time.time()
    prim = run(imps, "po", "vfd28", "Primary: VFD-28, proportional odds")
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
            X = design(d0, sp, fluid=g, pulm=s)
            sims = [float((f0.probs(X, p_) @ lv).mean()) for p_ in draws]
            pt = np.mean([float((f.probs(design(d, sp, fluid=g, pulm=s)) @ lv).mean()) for f, d in zip(prim["fits"][:5], prim["data"][:5])])
            curve.append(dict(source="pulmonary" if s else "abdominal", fluid_ml_kg=g, mean_vfd28=pt, lo=np.percentile(sims, 2.5), hi=np.percentile(sims, 97.5)))
    pd.DataFrame(curve).to_csv(TAB / "results_curve_vfd28_by_source.csv", index=False, encoding="utf-8-sig")

    eq_rows, eq_means = equivalence(prim, NBOOT)
    e = eq_rows[0]
    say(f"EQUIVALENCE (margin +/-2 d): Delta {e['estimate']:.2f} d; 90% CI {e['lo90']:.2f} to {e['hi90']:.2f}; 95% CI {e['lo95']:.2f} to {e['hi95']:.2f}; verdict: {e['verdict']}")
    for r in eq_rows:
        if r["quantity"].startswith("VFD"):
            say(f"  {r['quantity']}: {r['estimate']:.2f} (95% CI {r['lo95']:.2f} to {r['hi95']:.2f})")

    # proportional-odds check and hurdle
    for c in (1, 14, 21, 28):
        for d in imps:
            d[f"vfd_ge{c}"] = (d["vfd28"] >= c).astype(float)
        safe_run(imps, "logit", f"vfd_ge{c}", f"PO check: logit of VFD-28 >= {c}", analysis="po_check")
    for d in imps:
        d["vfd_surv"] = d["vfd28"].where(d["mort28"] == 0)
    safe_run(imps, "logit", "mort28", "Hurdle part 1 / secondary: death by day 28", analysis="secondary")
    safe_run(imps, "ols", "vfd_surv", "Hurdle part 2: VFD-28 among day-28 survivors", analysis="hurdle")
    safe_run(imps, "logit", "mort_hosp", "Hospital mortality", analysis="secondary")
    safe_run(imps, "logit", "new_imv_7d", "New invasive ventilation 24 h-day 7 (logistic; Fine-Gray substitute)", analysis="secondary")
    safe_run(imps, "po", "vfd28", "Exposure 0-6 h", expo="fluid6", pts=PTS6, analysis="secondary")

    # overlap weighting on fluid category
    cats, ow_e, ow_c = ["<30", "30-60", ">60"], [], []
    for d in imps:
        spz = make_spec(d, "fluid24", False, ("blood_ml_24h",))
        Zp = np.column_stack([design(d, spz, with_fluid=False), d["pulm"]])
        y = pd.cut(d["fluid24"], [-1, 30, 60, 1e9], labels=cats).cat.codes.to_numpy()
        pe = LogisticRegression(max_iter=5000, C=1e4).fit(Zp, y).predict_proba(Zp)
        w = (1 / pe[np.arange(len(d)), y]) / (1 / pe).sum(1)
        Dm = np.column_stack([(y == 1), (y == 2)]).astype(float)
        X = np.column_stack([Dm, d["pulm"], Dm * d["pulm"].to_numpy()[:, None]])
        f = POFit(d["vfd28"].to_numpy(float), X, w / w.mean())
        ow_e.append(f.beta); ow_c.append(f.cov)
    q, T, _, _ = rubin(ow_e, ow_c)
    for g, base_ in [("abdominal", 0), ("pulmonary", 1)]:
        for j, lab in enumerate(["30-60 vs <30", ">60 vs <30"]):
            Lc = np.zeros(5); Lc[j] = 1; Lc[3 + j] = base_
            est, lo, hi, p = contrast(q, T, Lc)
            RESULTS.append(dict(analysis="overlap_weighting", label="Overlap-weighted PO model (weights treated as fixed)", outcome="vfd28",
                                model="po", exposure="fluid category", group=g, contrast=lab, measure="odds ratio", est=np.exp(est),
                                lo=np.exp(lo), hi=np.exp(hi), p=p, p_interaction=wald_mi(ow_e, ow_c, [3, 4])[3], n=len(imps[0]), m=M))

    # subgroups
    subs = [("Hospital", "Mokdong", lambda d: d["hosp2"] == 0, True), ("Hospital", "Seoul", lambda d: d["hosp2"] == 1, True)]
    for name, col in [("Septic shock at T0", "shock_i"), ("Invasive ventilation at T0", "imv_t0"), ("Chronic heart failure", "hf"),
                      ("Chronic kidney disease", "ckd_any")]:
        subs += [(name, lab, lambda d, col=col, v=v: d[col] == v, True) for v, lab in [(1, "yes"), (0, "no")]]
    subs += [("Baseline PaO2/FiO2", "< 200", lambda d: d["pf_min"] < 200, True), ("Baseline PaO2/FiO2", ">= 200", lambda d: d["pf_min"] >= 200, True),
             ("Age", ">= 75", lambda d: d["age"] >= 75, True), ("Age", "< 75", lambda d: d["age"] < 75, True),
             ("Abdominal: source control <= 12 h", "yes", lambda d: (d["pulm"] == 0) & (d["source_control_12h"] == 1), False),
             ("Abdominal: source control <= 12 h", "no", lambda d: (d["pulm"] == 0) & (d["source_control_12h"] == 0), False)]
    for name, lev, fn, bs in subs:
        safe_run(imps, "po", "vfd28", f"{name}: {lev}", mask=fn, by_source=bs, analysis="subgroup")

    # sensitivity analyses
    sens = lambda lab, **k: safe_run(k.pop("imps", imps), "po", k.pop("outcome", "vfd28"), lab, analysis="sensitivity", **k)
    sens("Source code registered within 3 days of onset (Amendment 3.1)", mask=lambda d: np.where(d["pulm"] == 1, d["pneu_near"], d["abd_near"]).astype(bool))
    sens("Original exclusions: early ICU discharge and missing weight excluded", mask=lambda d: (~d["early_icu_discharge"].astype(bool)) & (~d["x_weight"].astype(bool)))
    sens("Excluding emergency arrivals coded as transfer", mask=lambda d: ~d["er_transfer_in"].astype(bool))
    sens("Excluding patients invasively ventilated at T0", mask=lambda d: d["imv_t0"] == 0)
    sens("Excluding 2020-2021", mask=lambda d: ~d["year"].isin([2020, 2021]))
    sens("Sepsis-3 with baseline SOFA 0 for all", mask=lambda d: d["sepsis3_base0"].astype(bool))
    sens("Sepsis-3 without CNS component", mask=lambda d: d["sepsis3_nocns"].astype(bool))
    sens("Exposure: order-based volume (Amendment 1)", expo="fluid24_ord")
    sens("Exposure: original definition (crystalloid >= 250 mL + albumin)", expo="fluid24_orig")
    sens("Exposure: charted intake in first 24 ICU hours (T0 = ICU admission, exposure only)", expo="fluid24_icu")
    sens("Exposure per kg ideal body weight", expo="fluid24_ibw")
    sens("VFD-28 with CPAP mode counted as non-invasive", outcome="vfd28_cpap")
    cc = df.dropna(subset=[c for c in CONT + ["vol24"] if c not in DROPPED]).copy()
    cc["shock_i"] = ((cc["vaso_any"] == 1) & (cc["lactate_t0"] > 2)).astype(int)
    for k, v in VOLS.items():
        cc[k] = cc[v] / cc["weight"]
    sens(f"Complete case (n = {len(cc)})", imps=[cc])

    ev = []
    for r in RESULTS:
        if r["analysis"] == "primary" and r["group"] in ("pulmonary", "abdominal"):
            a, b = evalue_or(r["est"], r["lo"], r["hi"], common=True)
            ev.append(dict(label=r["label"], group=r["group"], odds_ratio=r["est"], lo=r["lo"], hi=r["hi"], evalue_point=a, evalue_ci=b))
    pd.DataFrame(ev).to_csv(TAB / "results_evalues.csv", index=False, encoding="utf-8-sig")
    res = pd.DataFrame(RESULTS)
    res.to_csv(TAB / "results_models.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(eq_rows).to_csv(TAB / "results_equivalence.csv", index=False, encoding="utf-8-sig")
    eq_means.to_csv(TAB / "results_equivalence_adjusted_means.csv", index=False, encoding="utf-8-sig")
    show = res[res["analysis"].isin(["secondary", "hurdle", "po_check", "sensitivity", "subgroup", "overlap_weighting"])]
    say(show[["analysis", "label", "group", "est", "lo", "hi", "p_interaction", "n"]].round(3).to_string(index=False))
    for n_ in NOTES:
        say("NOTE: " + n_)
    (OUT / "stage10_summary.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
