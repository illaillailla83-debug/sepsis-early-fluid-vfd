"""Tables and figure of the exploratory causal forest analysis (SAP Section 8; Amendment 5). Aggregates only.

Nothing is estimated here. Pooled estimates are read from the files written by 25_causal_forest.py:
  tables/cf_<version>_pooled.csv, cf_<version>_by_imputation_estimates.csv, cf_<version>_by_imputation_importance.csv,
  tables/cf_<version>_variable_importance.csv, cf_<version>_conditional_estimates_distribution.csv
The patient-level files of out-of-bag estimates (data_derived/ for the hospital cohort, the MIMIC folder for MIMIC-IV) are
read locally, only to count patients per interval of the estimate by source of sepsis.
This script (which quantities, which rows, the form of the figure) was written before any forest result had been
read. Changed after results had been seen: the tick positions of the lower panels (after the first rendering) and the wording of
one pair of row labels ("Chronic heart failure", as in the subgroup table and figure of the supplement).

Outputs
  tables/cf_ms_summary.csv              one row per version: overlap, average differences, calibration test, distribution
  tables/cf_ms_subsets.csv              doubly robust differences within subsets (and pulmonary minus intra-abdominal)
  tables/cf_ms_importance.csv           variable importance with display names
  tables/cf_ms_histogram_by_source.csv  the numbers drawn in the upper panels of the figure
  figures/manuscript/FigureS5_causal_forest (.png 300 dpi and .pdf)
Usage: python -P -X utf8 analysis/26_causal_forest_tables_figures.py      (no arguments)
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT, TAB = ROOT / "data_derived", ROOT / "tables"
MIMIC = Path("path/to/local_mimic_folder")
M_EXPECTED = 20

VERSIONS = [
    dict(key="hospital_onset", cohort="hospital", title="Hospital cohort, onset to 24 h", short="Hospital cohort\nonset to 24 h",
         base=OUT, inp=OUT / "cf_input_hospital.csv.gz"),
    dict(key="hospital_icu", cohort="hospital", title="Hospital cohort, first 24 ICU h", short="Hospital cohort\nfirst 24 ICU h",
         base=OUT, inp=OUT / "cf_input_hospital.csv.gz"),
    dict(key="mimic", cohort="mimic", title="MIMIC-IV, first 24 ICU h", short="MIMIC-IV\nfirst 24 ICU h",
         base=MIMIC, inp=MIMIC / "cf_input_mimic.csv.gz"),
]

# (key in script 25, label when the characteristic is present, label when it is absent); order of the rows in table and figure
SUBSETS = [
    ("pulmonary", "Pulmonary sepsis", "Intra-abdominal sepsis"),
    ("shock", "Septic shock", "No septic shock"),
    ("imv_t0", "Invasive ventilation at time zero", "No invasive ventilation at time zero"),
    ("pf_below_200", "PaO2/FiO2 < 200 mm Hg", "PaO2/FiO2 ≥ 200 mm Hg"),
    ("heart_failure", "Chronic heart failure", "No chronic heart failure"),
    ("ckd", "Chronic kidney disease", "No chronic kidney disease"),
    ("age_75_or_more", "Age ≥ 75 years", "Age < 75 years"),
    ("seoul", "Seoul Hospital", "Mokdong Hospital"),
    ("abdominal_source_control_12h", "Intra-abdominal sepsis, source control within 12 h", "Intra-abdominal sepsis, no source control within 12 h"),
]

VARNAME = {
    "age": "Age", "weight": "Body weight", "bmi": "Body-mass index", "charlson": "Charlson comorbidity index",
    "s_resp": "SOFA respiratory score", "s_coag": "SOFA coagulation score", "s_liver": "SOFA hepatic score",
    "s_cv": "SOFA cardiovascular score", "s_cns": "SOFA neurological score", "s_renal": "SOFA renal score",
    "lactate_t0": "Lactate", "mbp_min": "Lowest mean arterial pressure", "hr_max": "Highest heart rate",
    "rr_max": "Highest respiratory rate", "temp_max": "Highest temperature", "pf_min": "Lowest PaO2/FiO2",
    "creatinine": "Creatinine", "bilirubin": "Total bilirubin", "platelet": "Platelet count", "albumin": "Albumin",
    "hb": "Hemoglobin", "wbc": "White-cell count", "crp": "C-reactive protein", "abx_delay_h": "Time from onset to first antibiotic",
    "blood_ml_24h": "Blood-product volume in the first 24 h", "male": "Male sex", "hf": "Heart failure",
    "cpd": "Chronic pulmonary disease", "ckd_any": "Chronic kidney disease", "liver": "Liver disease", "cancer": "Malignancy",
    "dm": "Diabetes", "vaso_any": "Vasopressor use", "source_control_12h": "Abdominal source control within 12 h",
    "surgery_24h": "Any operation within 24 h", "hosp2": "Hospital", "route_ward": "Admission from a ward",
    "route_OR": "Admission from the operating room", "resp_support": "Respiratory support at time zero", "year": "Calendar year",
    "period": "Admission period", "pulm": "Source of sepsis",
}


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def one(res, quantity):
    w = res[res["quantity"] == quantity]
    assert len(w) == 1, f"{quantity}: {len(w)} rows"
    return w.iloc[0]


def read(v, name):
    return pd.read_csv(TAB / f"cf_{v['key']}_{name}.csv")


def taus(v):
    """Per patient: mean out-of-bag estimate over the imputed data sets, and source (read locally; nothing is written per patient)."""
    o = pd.read_csv(v["base"] / f"cf_{v['key']}_oob.csv.gz", usecols=["imp", "i", "tau_hat"])
    assert o["imp"].nunique() == M_EXPECTED
    t = o.groupby("i")["tau_hat"].mean().sort_index()
    s = pd.read_csv(v["inp"], usecols=["imp", "i", "x_pulm"])
    s = s[s["imp"] == 1].set_index("i")["x_pulm"].sort_index()
    assert len(t) == len(s) and (t.index == s.index).all() and s.isin([0, 1]).all()
    return pd.DataFrame({"tau": t, "pulm": s.astype(int)})


def summary(v, t):
    res, by, dist = read(v, "pooled"), read(v, "by_imputation_estimates"), read(v, "conditional_estimates_distribution").iloc[0]
    n = by[by["quantity"] == "n"]
    assert len(n) == M_EXPECTED and n["n"].nunique() == 1
    r = dict(version=v["key"], m=len(n), n=int(n["n"].iloc[0]), n_treated_mean=n["n_treated"].mean(),
             n_treated_min=int(n["n_treated"].min()), n_treated_max=int(n["n_treated"].max()))
    for name, quantity in (("avg_all", "average:all"), ("avg_overlap", "average:overlap")):
        e = one(res, quantity)
        r.update({f"{name}_{k}": float(e[k]) for k in ("est", "se", "lo", "hi", "p")})
    for name, quantity in (("cal_mean", "calibration:mean.forest.prediction"), ("cal_diff", "calibration:differential.forest.prediction")):
        e = one(res, quantity)
        assert e["p_type"] == "one-sided"
        r.update({f"{name}_est": float(e["est"]), f"{name}_se": float(e["se"]), f"{name}_p_one_sided": float(e["p"]),
                  f"{name}_imputations_p_below_0.05": int(e["imputations_p_below_0.05"])})
    for k in ("min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max", "share_below_0.05", "share_above_0.95"):
        e = one(res, f"propensity:{k}")
        r.update({f"propensity_{k}": float(e["est"]), f"propensity_{k}_lowest": float(e["est_min"]), f"propensity_{k}_highest": float(e["est_max"])})
    for k in ("mean", "sd", "min", "max", "p05", "p25", "p50", "p75", "p95", "share_below_0"):
        r[f"tau_{k}"] = float(dist[k])
    # the patient-level file read here must be the one summarised by script 25
    assert len(t) == r["n"] == int(dist["n"]) and np.isclose(t["tau"].mean(), r["tau_mean"]) and np.isclose(t["tau"].median(), r["tau_p50"])
    for g, lev in (("pulmonary", 1), ("abdominal", 0)):
        x = t.loc[t["pulm"] == lev, "tau"]
        r.update({f"n_{g}": len(x), f"tau_p25_{g}": x.quantile(.25), f"tau_p50_{g}": x.median(), f"tau_p75_{g}": x.quantile(.75),
                  f"tau_share_below_0_{g}": float((x < 0).mean())})
    return r


def subsets(v):
    res, by = read(v, "pooled"), read(v, "by_imputation_estimates")
    rows = []
    for key, lab1, lab0 in SUBSETS:
        for lev, lab in ((1, lab1), (0, lab0)):
            q = f"subset:{key}={lev}"
            w, b = res[res["quantity"] == q], by[by["quantity"] == q]
            if not len(w):
                continue                                      # subset not defined in this cohort
            e = w.iloc[0]
            rows.append(dict(version=v["key"], subset=key, level=str(lev), label=lab, n_mean=b["n"].mean(), n_min=int(b["n"].min()),
                             n_max=int(b["n"].max()), n_treated_mean=b["n_treated"].mean(), imputations_estimated=int(b["est"].notna().sum()),
                             est=e.get("est"), se=e.get("se"), lo=e.get("lo"), hi=e.get("hi"), p=e.get("p")))
        d = res[res["quantity"] == f"difference:{key} (1 minus 0)"]
        if len(d):
            e = d.iloc[0]
            rows.append(dict(version=v["key"], subset=key, level="difference", label=f"{lab1} minus {lab0}", est=e["est"], se=e["se"],
                             lo=e["lo"], hi=e["hi"], p=e["p"]))
    return rows


def importance(v):
    vi, by = read(v, "variable_importance"), read(v, "by_imputation_importance")
    tot = by.groupby("imp")["importance"].sum()
    assert by["imp"].nunique() == M_EXPECTED
    vi["label"] = vi["variable"].map(VARNAME)
    assert vi["label"].notna().all(), f"no display name: {vi.loc[vi['label'].isna(), 'variable'].tolist()}"
    vi["n_covariates"], vi["sum_over_covariates_min"], vi["sum_over_covariates_max"] = len(vi), tot.min(), tot.max()
    return vi


def histogram(T):
    """Common intervals for the three versions; percentage of the patients of each source per interval."""
    allv = np.concatenate([t["tau"].to_numpy() for t in T.values()])
    span = allv.max() - allv.min()
    width = next(w for w in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0) if span / w <= 45)
    edges = np.round(np.arange(np.floor(allv.min() / width) * width, np.ceil(allv.max() / width) * width + width / 2, width), 6)
    rows = []
    for key, t in T.items():
        for g, lev in (("pulmonary", 1), ("abdominal", 0)):
            x = t.loc[t["pulm"] == lev, "tau"]
            cnt = np.histogram(x, bins=edges)[0]
            assert cnt.sum() == len(x)
            rows += [dict(version=key, source=g, lower=a, upper=b, patients=int(c), percent=100 * c / len(x)) for a, b, c in zip(edges[:-1], edges[1:], cnt)]
    return pd.DataFrame(rows), edges, width


def figure(S, H, edges, width, SUB, st):
    COL, LS, MK, NAME, INK, MUTED, GRID = st.COL, st.LS, st.MK, st.NAME, st.INK, st.MUTED, st.GRID
    fig = plt.figure(figsize=(7.2, 7.7))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.1, 5.0], hspace=0.27)
    top = outer[0].subgridspec(1, 3, wspace=0.08)
    bot = outer[1].subgridspec(1, 4, width_ratios=[2.5, 1.5, 1.5, 1.5], wspace=0.07)

    # ---- upper panels: distribution of the out-of-bag conditional estimates by source
    axes = []
    for j, v in enumerate(VERSIONS):
        ax = fig.add_subplot(top[0, j], sharey=axes[0] if axes else None)
        axes.append(ax)
        for g in ("pulmonary", "abdominal"):
            h = H[(H["version"] == v["key"]) & (H["source"] == g)].sort_values("lower")
            pct = h["percent"].to_numpy()
            ax.step(edges, np.append(pct, pct[-1]), where="post", color=COL[g], lw=1.4, ls=LS[g])
        ax.axvline(0, color="#999999", lw=0.7)
        ax.set_title(f"{'ABC'[j]}  {v['title']}", loc="left", fontsize=8.5, color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
        ax.set_xlim(edges[0], edges[-1])
        if j:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel(f"Patients per {width:g}-day interval (%)")
    axes[1].set_xlabel("Out-of-bag conditional estimate of the difference in ventilator-free days (days)")
    axes[0].legend(handles=[Line2D([], [], color=COL[g], lw=1.4, ls=LS[g], label=NAME[g]) for g in ("pulmonary", "abdominal")],
                   frameon=False, fontsize=7.5, loc="upper left", handlelength=2.6, borderaxespad=0.2)

    # ---- lower panels: doubly robust average differences, all patients and subsets
    rows, y, yy = [("avg", "all", "All patients"), ("avg", "overlap", "All patients, overlap-weighted")], 0.0, []
    for key, lab1, lab0 in SUBSETS:
        rows += [None, ("sub", (key, "1"), lab1), ("sub", (key, "0"), lab0)]
    for r in rows:
        y -= 0.45 if r is None else 1.0
        yy.append(y)
    ax_l = fig.add_subplot(bot[0, 0])
    ax_l.set_xlim(0, 1), ax_l.set_ylim(y - 0.8, -0.2), ax_l.axis("off")
    for r, yi in zip(rows, yy):
        if r is not None:
            ax_l.text(1.0, yi, r[2].replace("PaO2/FiO2", "PaO$_2$/FiO$_2$"), ha="right", va="center", fontsize=7.5, color=INK)

    def est(v, r):
        if r[0] == "avg":
            s = S[S["version"] == v["key"]].iloc[0]
            return tuple(float(s[f"avg_{r[1]}_{k}"]) for k in ("est", "lo", "hi"))
        w = SUB[(SUB["version"] == v["key"]) & (SUB["subset"] == r[1][0]) & (SUB["level"] == r[1][1])]
        if not len(w) or not np.isfinite(w["est"].iloc[0]):
            return None
        return tuple(float(w[k].iloc[0]) for k in ("est", "lo", "hi"))

    drawn = [e for v in VERSIONS for r in rows if r is not None for e in [est(v, r)] if e is not None]
    lo, hi = min(e[1] for e in drawn), max(e[2] for e in drawn)
    xlim = (max(np.floor(lo - 0.3), -10.0), min(np.ceil(hi + 0.3), 10.0))
    paxes = []
    for j, v in enumerate(VERSIONS):
        ax = fig.add_subplot(bot[0, j + 1], sharex=paxes[0] if paxes else None)
        paxes.append(ax)
        ax.set_xlim(*xlim), ax.set_ylim(y - 0.8, -0.2)
        ax.set_xticks([t for t in range(-10, 11, 2) if xlim[0] < t < xlim[1]])
        ax.axvline(0, color="#999999", lw=0.7)
        ax.set_yticks([]), ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
        ax.set_title(f"{'DEF'[j]}  {v['short']}", loc="left", fontsize=8.5, color=INK, linespacing=1.15)
        for r, yi in zip(rows, yy):
            e = None if r is None else est(v, r)
            if e is None:
                continue
            g = {("pulmonary", "1"): "pulmonary", ("pulmonary", "0"): "abdominal"}.get(r[1]) if r[0] == "sub" else None
            col, mk, ms = (COL[g], MK[g], 4.4) if g else (INK, "D" if r[0] == "avg" else "o", 4.0 if r[0] == "avg" else 3.6)
            ax.plot([max(e[1], xlim[0]), min(e[2], xlim[1])], [yi, yi], color=col, lw=1.1, solid_capstyle="butt")
            if e[1] < xlim[0]:
                ax.plot(xlim[0] + 0.1, yi, marker="<", ms=3.5, color=col, clip_on=False)
            if e[2] > xlim[1]:
                ax.plot(xlim[1] - 0.1, yi, marker=">", ms=3.5, color=col, clip_on=False)
            ax.plot(e[0], yi, marker=mk, ms=ms, color=col, mec="white", mew=0.5)
    paxes[1].set_xlabel("Difference in mean ventilator-free days, more than 60 vs. 60 mL/kg or less (days)")
    st.save(fig, "FigureS5_causal_forest")
    return xlim


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    st = load_module("ms23", "23_manuscript_tables_figures.py")      # colours, fonts and save() of the other manuscript figures
    plt.rcParams.update(st.STYLE)
    pd.set_option("display.width", 250)

    T = {v["key"]: taus(v) for v in VERSIONS}
    S = pd.DataFrame([summary(v, T[v["key"]]) for v in VERSIONS])
    SUB = pd.DataFrame([r for v in VERSIONS for r in subsets(v)])
    VI = pd.concat([importance(v) for v in VERSIONS], ignore_index=True)
    H, edges, width = histogram(T)
    # the two hospital versions use the same patients and the same subsets
    a, b = (SUB[(SUB["version"] == k) & (SUB["level"] != "difference")].set_index(["subset", "level"])["n_mean"] for k in ("hospital_onset", "hospital_icu"))
    assert a.equals(b), "subset sizes differ between the two hospital versions"

    S.to_csv(TAB / "cf_ms_summary.csv", index=False, encoding="utf-8-sig")
    SUB.to_csv(TAB / "cf_ms_subsets.csv", index=False, encoding="utf-8-sig")
    VI.to_csv(TAB / "cf_ms_importance.csv", index=False, encoding="utf-8-sig")
    H.to_csv(TAB / "cf_ms_histogram_by_source.csv", index=False, encoding="utf-8-sig")

    print(S.set_index("version").T.round(4).to_string())
    print(SUB.round(3).to_string(index=False))
    print(VI[VI["rank"] <= 12][["version", "rank", "variable", "label", "mean", "min", "max", "sum_over_covariates_min", "sum_over_covariates_max"]].round(4).to_string(index=False))
    print(f"histogram: interval {width:g} days, {len(edges) - 1} intervals from {edges[0]:g} to {edges[-1]:g}; smallest non-empty count "
          f"{int(H.loc[H['patients'] > 0, 'patients'].min())}")
    xlim = figure(S, H, edges, width, SUB, st)
    print(f"lower panels: x axis {xlim[0]:g} to {xlim[1]:g} days")
    print("done")


if __name__ == "__main__":
    main()
