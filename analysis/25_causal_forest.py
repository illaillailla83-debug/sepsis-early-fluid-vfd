"""Exploratory heterogeneity analysis with a causal forest (SAP Section 8; Amendment 5).

Contrast: 24-h fluid volume > 60 vs <= 60 mL/kg; outcome VFD-28 in days. One forest per imputed data set (the imputed data
sets of the primary analysis, regenerated with the same code and seed; the script stops unless the stored model estimates
are reproduced). The forests are fitted by 25_causal_forest.R (R package grf); the estimates are pooled here by Rubin's rules.

Versions
  hospital_onset  hospital cohort, primary exposure (charted intake, onset to +24 h)      pre-specified
  hospital_icu    hospital cohort, volume charted in the first 24 ICU hours               not pre-specified (Amendment 5 item 6)
  mimic           MIMIC-IV, intravenous volume in the first 24 ICU hours                  not pre-specified (Amendment 5 item 6)

Usage: python -P -X utf8 analysis/25_causal_forest.py hospital|mimic [null|signal]
  null   : pipeline check; treatment permuted, so there is no effect and no heterogeneity by construction (3 imputations)
  signal : pipeline check; permuted treatment and a known effect added to the outcome (2 days, 5 days in pulmonary patients)
  The checks write to the session scratch folder only and print aggregates.
Outputs (aggregates only): tables/cf_<version>_*.csv; data_derived/stage25_<cohort>_summary.txt
Patient-level intermediate files stay beside the analysis data (data_derived/ for the hospital, the MIMIC folder for MIMIC-IV).
"""
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT, TAB = ROOT / "data_derived", ROOT / "tables"
MIMIC = Path("path/to/local_mimic_folder")
RSCRIPT = Path("path/to/Rscript")
CUT = 60.0                                   # mL/kg, SAP Section 8
NTREE, NTHREAD, SEED_CF = 4000, 8, 20261222  # grf results depend on the seed and on the number of threads
SEED_OFFSET = {"hospital_onset": 0, "hospital_icu": 1000, "mimic": 2000}

COHORT = sys.argv[1] if len(sys.argv) > 1 else ""
CHECK = sys.argv[2] if len(sys.argv) > 2 else ""
assert COHORT in ("hospital", "mimic") and CHECK in ("", "null", "signal"), __doc__
SCRATCH = Path(os.environ.get("CF_SCRATCH", ""))
sys.argv = [sys.argv[0]]                     # scripts 10 and 22 read their own options from sys.argv when they are loaded
LOG = []


def say(s=""):
    LOG.append(str(s))
    print(s, flush=True)


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def check_refit(P, imps, label, expo, analysis, stored):
    """The regenerated imputed data sets must give the model estimates already reported."""
    res = P.run(imps, "po", "vfd28", label, expo=expo, analysis=analysis)
    new = pd.DataFrame(res["rows"]).set_index("group")
    old = pd.read_csv(stored)
    old = old[old["label"] == label].set_index("group")
    assert len(old) == 3 and len(imps) == int(old["m"].iloc[0]), f"stored model not found or m differs: {label}"
    for g in new.index:
        assert np.allclose(new.loc[g, ["est", "lo", "hi"]].to_numpy(float), old.loc[g, ["est", "lo", "hi"]].to_numpy(float), rtol=1e-6), \
            f"refit differs from the stored result ({label}, {g})"
    say(f"imputed data sets reproduce the stored estimates of '{label}'")


def write_input(imps, xcols, wdefs, subsets, path):
    parts, rng = [], np.random.default_rng(SEED_CF)
    for k, d in enumerate(imps, start=1):
        f = pd.DataFrame({"imp": k, "i": np.arange(len(d)), "y": d["vfd28"].to_numpy(float)})
        perm = rng.permutation(len(d))
        for name, col in wdefs.items():
            w = (d[col].to_numpy(float) > CUT).astype(int)
            f[f"w_{name}"] = w[perm] if CHECK else w
        if CHECK == "signal":                # known effect of the (permuted) first treatment: 2 days, 5 days if pulmonary
            f["y"] = f["y"] + f[f"w_{next(iter(wdefs))}"] * (2.0 + 3.0 * d["pulm"].to_numpy(float))
        for c in xcols:
            f[f"x_{c}"] = d[c].to_numpy(float)
        for name, fn in subsets.items():
            f[f"sg_{name}"] = np.asarray(fn(d), float)
        assert f[[c for c in f if not c.startswith("sg_")]].notna().all().all(), "missing value in outcome, treatment or covariates"
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(path, index=False, compression="gzip")
    return out


def rubin1(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    m = len(est)
    b = est.var(ddof=1) if m > 1 else 0.0
    return est.mean(), float(np.sqrt((se ** 2).mean() + (1 + 1 / m) * b))


def pooled_row(version, quantity, e, one_sided=False):
    """e: rows of one quantity over the imputed data sets (est, se, n, n_treated)."""
    e = e.sort_values("imp")
    if e["est"].isna().any():
        return dict(version=version, quantity=quantity, n=int(e["n"].iloc[0]), n_treated=int(e["n_treated"].iloc[0]), m=len(e))
    q, se = rubin1(e["est"], e["se"])
    z = q / se
    r = dict(version=version, quantity=quantity, est=q, se=se, lo=q - 1.959964 * se, hi=q + 1.959964 * se,
             p=float(stats.norm.sf(z)) if one_sided else float(2 * stats.norm.sf(abs(z))), p_type="one-sided" if one_sided else "two-sided",
             est_min=e["est"].min(), est_max=e["est"].max(), m=len(e))
    if e["n"].notna().all():
        r.update(n=int(e["n"].iloc[0]), n_treated=int(e["n_treated"].iloc[0]),
                 n_treated_min=int(e["n_treated"].min()), n_treated_max=int(e["n_treated"].max()))
    if one_sided:
        r["imputations_p_below_0.05"] = int((e["p"] < 0.05).sum())
    return r


def pool(version, prefix, pfile, labels):
    est = pd.read_csv(f"{prefix}_estimates.csv")
    rows = []
    for q in ("average:all", "average:overlap"):
        rows.append(pooled_row(version, q, est[est["quantity"] == q]))
    for q in ("calibration:mean.forest.prediction", "calibration:differential.forest.prediction"):
        rows.append(pooled_row(version, q, est[est["quantity"] == q], one_sided=True))
    for name in labels:
        pair = {}
        for lev in (1, 0):
            e = est[est["quantity"] == f"subset:{name}={lev}"]
            rows.append(pooled_row(version, f"subset:{name}={lev}", e))
            pair[lev] = e.sort_values("imp")
        if not (pair[1]["est"].isna().any() or pair[0]["est"].isna().any()):
            diff = pd.DataFrame({"imp": pair[1]["imp"].to_numpy(), "est": pair[1]["est"].to_numpy() - pair[0]["est"].to_numpy(),
                                 "se": np.sqrt(pair[1]["se"].to_numpy() ** 2 + pair[0]["se"].to_numpy() ** 2),
                                 "n": np.nan, "n_treated": np.nan})
            rows.append(pooled_row(version, f"difference:{name} (1 minus 0)", diff))
    for q in sorted(set(est["quantity"]) - {r["quantity"] for r in rows}):
        if q.startswith(("propensity:", "oob:")):
            e = est[est["quantity"] == q]["est"]
            rows.append(dict(version=version, quantity=q, est=e.mean(), est_min=e.min(), est_max=e.max(), m=len(e)))
    n0 = est[est["quantity"] == "n"].sort_values("imp")
    rows.append(dict(version=version, quantity="patients", n=int(n0["n"].iloc[0]), n_treated=int(n0["n_treated"].iloc[0]),
                     n_treated_min=int(n0["n_treated"].min()), n_treated_max=int(n0["n_treated"].max()), m=len(n0)))
    res = pd.DataFrame(rows)

    vi = pd.read_csv(f"{prefix}_importance.csv").groupby("variable")["importance"].agg(["mean", "min", "max"])
    vi = vi.sort_values("mean", ascending=False).reset_index()
    vi.insert(0, "rank", np.arange(1, len(vi) + 1))
    vi.insert(0, "version", version)

    o = pd.read_csv(pfile).groupby("i").agg(tau=("tau_hat", "mean"), w_hat=("w_hat", "mean"))   # per patient, mean over imputations
    t = o["tau"]
    qs = {f"p{int(p * 100):02d}": float(t.quantile(p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)}
    dist = dict(version=version, n=len(t), mean=t.mean(), sd=t.std(), min=t.min(), max=t.max(), share_below_0=float((t < 0).mean()), **qs)
    width = float(np.clip(np.round((t.max() - t.min()) / 30, 2), 0.05, None))
    edges = np.arange(np.floor(t.min() / width) * width, t.max() + width, width)
    cnt = np.histogram(t, bins=edges)[0]
    hist = pd.DataFrame({"version": version, "lower": edges[:-1], "upper": edges[1:], "patients": cnt})
    return res, vi, pd.DataFrame([dist]), hist


def run_version(version, inp, wname, labels, base):
    """Fit the forests in R, then pool. `base` is the folder for the patient-level file."""
    if CHECK:
        prefix, pfile = SCRATCH / f"cf_check_{CHECK}_{version}_by_imputation", SCRATCH / f"cf_check_{CHECK}_{version}_oob.csv.gz"
    else:
        prefix, pfile = TAB / f"cf_{version}_by_imputation", base / f"cf_{version}_oob.csv.gz"
    rel = lambda p: os.path.relpath(p, ROOT) if Path(p).is_relative_to(ROOT) else str(p)     # no non-ASCII characters on the command line
    cmd = [str(RSCRIPT), "--vanilla", "analysis/25_causal_forest.R", rel(inp), f"w_{wname}", rel(prefix), rel(pfile),
           str(SEED_CF + SEED_OFFSET[version]), str(NTREE), str(NTHREAD)]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "R_LIBS_USER": ""})
    say(r.stdout.strip())
    assert r.returncode == 0, f"R failed for {version}:\n{r.stderr}"
    say(f"[{version}] forests fitted in {time.time() - t0:.0f} s")
    notes = Path(f"{prefix}_notes.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    for line in notes[2:12]:
        say(f"[{version}] grf note: {line}")
    res, vi, dist, hist = pool(version, prefix, pfile, labels)
    show = res[res["quantity"].str.startswith(("average", "calibration", "subset", "difference", "patients"))]
    cols = [c for c in ["quantity", "est", "se", "lo", "hi", "p", "p_type", "est_min", "est_max", "n", "n_treated", "imputations_p_below_0.05"] if c in show]
    say(show[cols].round(3).to_string(index=False))
    say(res[res["quantity"].str.startswith(("propensity", "oob"))][["quantity", "est", "est_min", "est_max"]].round(4).to_string(index=False))
    say("conditional estimates (out-of-bag, mean over imputations):\n" + dist.round(3).to_string(index=False))
    say("variable importance:\n" + vi[["rank", "variable", "mean", "min", "max"]].round(4).to_string(index=False))
    if not CHECK:
        res.to_csv(TAB / f"cf_{version}_pooled.csv", index=False, encoding="utf-8-sig")
        vi.to_csv(TAB / f"cf_{version}_variable_importance.csv", index=False, encoding="utf-8-sig")
        dist.to_csv(TAB / f"cf_{version}_conditional_estimates_distribution.csv", index=False, encoding="utf-8-sig")
        hist.to_csv(TAB / f"cf_{version}_conditional_estimates_histogram.csv", index=False, encoding="utf-8-sig")


def describe_binary(imps, cols):
    """Imputed binary covariates are not rounded by the imputation code; report how many values are not 0 or 1."""
    d = imps[0]
    bad = {c: int((~d[c].isin([0, 1])).sum()) for c in cols}
    say("values other than 0/1 in binary covariates (first imputed data set): " + str({k: v for k, v in bad.items() if v} or "none"))


def hospital():
    P = load_module("primary", "10_primary_analysis.py")
    df = P.load()
    miss = df[P.CONT].isna().mean()
    P.DROPPED = [v for v in P.CONT if miss[v] > 0.40]
    m = 3 if CHECK else P.M
    assert df["vfd28"].notna().all()
    say(f"hospital cohort n = {len(df)}; dropped covariates {P.DROPPED}; imputed data sets {m}; check mode: {CHECK or 'no'}")
    t0 = time.time()
    imps = P.impute(df, m, P.SEED, P.DROPPED)
    say(f"imputation done in {time.time() - t0:.0f} s")
    if not CHECK:
        check_refit(P, imps, "Primary: VFD-28, proportional odds", "fluid24", "primary", TAB / "results_models.csv")
        check_refit(P, imps, "Exposure: charted intake in first 24 ICU hours (T0 = ICU admission, exposure only)", "fluid24_icu",
                    "sensitivity", TAB / "results_models.csv")
    xcols = [c for c in P.CONT + P.BIN if c not in P.DROPPED] + ["hosp2", "route_ward", "route_OR", "resp_support", "year", "pulm"]
    describe_binary(imps, P.BIN + ["hosp2", "route_ward", "route_OR", "pulm"])
    flag = lambda col: (lambda d: np.where(d[col].isin([0, 1]), d[col], np.nan))
    subsets = {"pulmonary": flag("pulm"), "seoul": flag("hosp2"), "shock": flag("shock_i"), "imv_t0": flag("imv_t0"),
               "pf_below_200": lambda d: (d["pf_min"] < 200).astype(float), "heart_failure": flag("hf"), "ckd": flag("ckd_any"),
               "age_75_or_more": lambda d: (d["age"] >= 75).astype(float),
               "abdominal_source_control_12h": lambda d: np.where((d["pulm"] == 0) & d["source_control_12h"].isin([0, 1]), d["source_control_12h"], np.nan)}
    inp = (SCRATCH / f"cf_check_{CHECK}_input_hospital.csv.gz") if CHECK else OUT / "cf_input_hospital.csv.gz"
    f = write_input(imps, xcols, {"onset": "fluid24", "icu": "fluid24_icu"}, subsets, inp)
    say(f"forest input: {len(xcols)} covariates; share above {CUT:g} mL/kg, onset window {f['w_onset'].mean():.3f}, ICU window {f['w_icu'].mean():.3f}")
    run_version("hospital_onset", inp, "onset", list(subsets), OUT)
    if CHECK != "signal":                      # the known effect is attached to the first treatment column only
        run_version("hospital_icu", inp, "icu", list(subsets), OUT)


def mimic():
    M22 = load_module("mimic22", "22_mimic_analysis.py")     # patches its own copy of script 10 (covariates, loading)
    P = M22.P
    df = M22.load()
    miss = df[M22.CONT].isna().mean()
    P.DROPPED = [v for v in M22.CONT if miss[v] > 0.40]
    m = 3 if CHECK else P.M
    assert df["vfd28"].notna().all()
    say(f"MIMIC-IV n = {len(df)}; dropped covariates {P.DROPPED}; imputed data sets {m}; check mode: {CHECK or 'no'}")
    t0 = time.time()
    imps = M22.add_exposures(P.impute(df, m, P.SEED, P.DROPPED))
    say(f"imputation done in {time.time() - t0:.0f} s")
    if not CHECK:
        check_refit(P, imps, "MIMIC-IV primary: VFD-28, proportional odds (IV volume, first 24 ICU hours)", "fluid24", "primary",
                    TAB / "mimic_results_models.csv")
    xcols = [c for c in M22.CONT + M22.BIN if c not in P.DROPPED] + ["resp_support", "period", "pulm"]
    describe_binary(imps, M22.BIN + ["pulm"])
    flag = lambda col: (lambda d: np.where(d[col].isin([0, 1]), d[col], np.nan))
    subsets = {"pulmonary": flag("pulm"), "shock": flag("shock_i"), "imv_t0": flag("imv_t0"), "heart_failure": flag("hf"),
               "ckd": flag("ckd_any"), "age_75_or_more": lambda d: (d["age"] >= 75).astype(float)}
    inp = (SCRATCH / f"cf_check_{CHECK}_input_mimic.csv.gz") if CHECK else MIMIC / "cf_input_mimic.csv.gz"
    f = write_input(imps, xcols, {"icu": "fluid24"}, subsets, inp)
    say(f"forest input: {len(xcols)} covariates; share above {CUT:g} mL/kg, first 24 ICU hours {f['w_icu'].mean():.3f}")
    run_version("mimic", inp, "icu", list(subsets), MIMIC)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    assert RSCRIPT.exists(), f"Rscript not found: {RSCRIPT}"
    if CHECK:
        assert SCRATCH.is_dir() and str(SCRATCH) != ".", "set CF_SCRATCH to an existing folder for the pipeline checks"
    t0 = time.time()
    (hospital if COHORT == "hospital" else mimic)()
    say(f"total run time {time.time() - t0:.0f} s")
    if not CHECK:
        (OUT / f"stage25_{COHORT}_summary.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
