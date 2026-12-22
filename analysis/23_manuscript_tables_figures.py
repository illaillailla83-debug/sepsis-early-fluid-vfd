"""Manuscript tables and figures: hospital cohort and MIMIC-IV side by side. Aggregates only.

Model estimates are NOT recomputed here. They are read from
  tables/results_*.csv            hospital cohort            (script 10)
  tables/mimic_results_*.csv      MIMIC-IV v3.1              (script 22)
  tables/posthoc_icuanchor_*.csv  hospital, ICU-anchored     (script 24, post hoc displays)
Patient-level files are read locally only to compute crude descriptives (medians, counts) and histograms.

Outputs
  tables/ms_outcomes_crude.csv, ms_fluid_crude.csv, ms_mimic_baseline.csv, ms_mimic_flow.csv
  figures/Figure1..4, FigureS1..S4 (.png 300 dpi and .pdf)
Usage: python -P -X utf8 analysis/23_manuscript_tables_figures.py      (no arguments)
"""
import importlib.util
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT, TAB, FIG = ROOT / "data_derived", ROOT / "tables", ROOT / "figures" / "manuscript"   # own folder: stage 7/11 figures keep theirs
MIMIC_SRC = Path("path/to/mimic-iv-3.1")

# Okabe-Ito blue / vermillion; identity is never colour alone (line style, marker shape and direct labels differ too).
COL = {"pulmonary": "#0072B2", "abdominal": "#D55E00"}
LS = {"pulmonary": "-", "abdominal": (0, (5, 2))}
MK = {"pulmonary": "s", "abdominal": "o"}
NAME = {"pulmonary": "Pulmonary", "abdominal": "Intra-abdominal"}
INK, MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"
STYLE = {"font.family": "Arial", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42}


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figure:", name)


def mi(x, nd=1):
    x = x.dropna()
    return f"{x.median():.{nd}f} ({x.quantile(.25):.{nd}f}–{x.quantile(.75):.{nd}f})" if len(x) else ""


def npct(x):
    x = x.astype(float)
    return f"{int(x.sum()):,} ({x.mean() * 100:.1f})"


def smd(x, g):
    a, b = x[g].astype(float), x[~g].astype(float)
    s = np.sqrt((a.var() + b.var()) / 2)
    return f"{(a.mean() - b.mean()) / s:.2f}" if s > 0 else ""


# ------------------------------------------------------------------ crude descriptives
def outcome_rows(d, cohort):
    rows = []
    for lab, g in [("Pulmonary", d[d["pulm"] == 1]), ("Intra-abdominal", d[d["pulm"] == 0]), ("All", d)]:
        v, ar = g["vfd28"], g["new_imv_7d"].dropna()
        rows.append(dict(cohort=cohort, source=lab, n=len(g), vfd_median=v.median(), vfd_q1=v.quantile(.25), vfd_q3=v.quantile(.75),
                         vfd_mean=v.mean(), vfd_sd=v.std(), vfd0_n=int((v == 0).sum()), vfd28_n=int((v == 28).sum()),
                         death28_n=int(g["mort28"].sum()), hosp_death_n=int(g["mort_hosp"].sum()), imv_t0_n=int(g["imv_t0"].sum()),
                         new_imv_at_risk=len(ar), new_imv_n=int(ar.sum())))
    return rows


def fluid_rows(d, cohort, exposures, strata):
    rows = []
    for elab, x in exposures:
        for slab, m in strata:
            r = dict(cohort=cohort, exposure=elab, stratum=slab)
            for s, key in ((1, "pulm"), (0, "abd")):
                k = x[m & (d["pulm"] == s)]
                o = k.dropna()
                r.update({f"n_{key}": len(k), f"n_obs_{key}": len(o), f"median_{key}": o.median(), f"q1_{key}": o.quantile(.25), f"q3_{key}": o.quantile(.75)})
            rows.append(r)
    return rows


def mimic_baseline(d):
    g = d["pulm"] == 1
    rows = [("n", f"{int(g.sum()):,}", f"{int((~g).sum()):,}", "", "")]

    def c(label, col, nd=1):
        x = d[col] if isinstance(col, str) else col
        rows.append((label, mi(x[g], nd), mi(x[~g], nd), smd(x, g), f"{x.isna().mean() * 100:.1f}"))

    def b(label, ser):
        rows.append((label, npct(ser[g]), npct(ser[~g]), smd(ser, g), "0.0"))

    def head(label):
        rows.append((label, "", "", "", ""))

    c("Age, years", "age", 0), b("Male sex", d["male"]), c("Body weight, kg", "weight"), c("Body-mass index, kg/m²", "bmi")
    head("Admission period (anchor-year group)")
    for i, lab in enumerate(["2008–2010", "2011–2013", "2014–2016", "2017–2019", "2020–2022"]):
        b("  " + lab, d["period"] == i)
    b("Discharge diagnoses coded in ICD-10", d["icd10_era"].astype(bool))
    head("First care unit")
    for u in d["unit"].value_counts().index:
        b("  " + re.sub(r"\s*\(.*\)$", "", str(u)).replace("other", "Other"), d["unit"] == u)
    head("Comorbidity")
    for k, lab in (("hf", "Heart failure"), ("cpd", "Chronic pulmonary disease"), ("ckd_any", "Chronic kidney disease"), ("liver", "Liver disease"),
                   ("cancer", "Malignancy"), ("dm", "Diabetes")):
        b("  " + lab, d[k])
    head("Severity")
    c("  SOFA score (worst, −48 to +24 h of onset)", "sofa_max", 0), c("  Lactate, mmol/L", "lactate_t0"), c("  Lowest mean arterial pressure, mm Hg", "mbp_min", 0)
    b("  Vasoactive drug", d["vaso_any"]), b("  Septic shock (vasoactive drug and lactate > 2)", d["shock"])
    c("  Lowest PaO2/FiO2, mm Hg", "pf_min", 0), c("  Lowest Glasgow Coma Scale", "gcs_min", 0)
    c("  Highest heart rate, /min", "hr_max", 0), c("  Highest respiratory rate, /min", "rr_max", 0), c("  Highest temperature, °C", "temp_max")
    head("Respiratory support at ICU admission")
    for k, lab in (("none/low-flow", "None or low-flow oxygen"), ("HFNC", "High-flow nasal cannula"), ("NIV", "Non-invasive ventilation"), ("invasive", "Invasive ventilation")):
        b("  " + lab, d["resp_t0"] == k)
    head("Laboratory values")
    for k, lab in (("creatinine", "Creatinine, mg/dL"), ("bilirubin", "Total bilirubin, mg/dL"), ("platelet", "Platelets, ×10³/µL"), ("albumin", "Albumin, g/dL"),
                   ("hb", "Haemoglobin, g/dL"), ("wbc", "White-cell count, ×10³/µL")):
        c("  " + lab, k)
    head("Timing and treatment")
    lead = (pd.to_datetime(d["intime"]) - pd.to_datetime(d["t0"])).dt.total_seconds() / 3600
    c("  Sepsis onset to ICU admission, h (negative: onset after admission)", lead), c("  Onset to first antibiotic, h", "abx_delay_h")
    b("  ICU stay shorter than 24 h", d["icu_los_h"] < 24), b("  Blood products in first 24 ICU hours", d["blood_ml_24h"] > 0)
    head("Intravenous fluid")
    c("  First 24 ICU hours, mL/kg", d["vol24"] / d["weight"]), c("  First 6 ICU hours, mL/kg", d["vol6"] / d["weight"])
    b("  No charted intravenous input in first 24 ICU hours", d["vol24"].isna())
    b("  Pre-admission (non-ICU) volume entry", d["pre_ml"] > 0)
    c("  First 24 ICU hours plus pre-admission entry, mL/kg", (d["vol24"] + d["pre_ml"]) / d["weight"])
    pd.DataFrame(rows, columns=["Characteristic", "Pulmonary", "Intra-abdominal", "SMD", "Missing, %"]).to_csv(TAB / "ms_mimic_baseline.csv", index=False, encoding="utf-8-sig")


def hospital_flow_numbers(pre, sofa, s5, dh):
    """Same counts as the flow figure (stage 7), written to a file so that the manuscript text is filled from it."""
    src = s5["source"].value_counts()
    cur = s5[s5["source"].isin(["pulmonary", "abdominal"])]
    f = dict(first_icu_admissions=len(pre), suspected=int(pre["t0"].notna().sum()), sepsis3=int(sofa["sepsis3"].sum()),
             neither=int(src["neither"]), both=int(src["both"]), pulmonary_or_abdominal=len(cur))
    for key, c in (("x_covid", "x_covid"), ("x_dialysis", "x_dialysis"), ("x_transplant", "x_transplant"), ("x_early_death", "x_early_death")):
        f[key] = int(cur[c].sum())
        cur = cur[~cur[c]]
    f["eligible"] = len(cur)
    for g in ("pulmonary", "abdominal"):
        k = cur[cur["source"] == g]
        f[f"eligible_{g}"] = len(k)
        f[f"{g}_mokdong"], f[f"{g}_seoul"] = int((k["hospital"] == "목동병원").sum()), int((k["hospital"] == "서울병원").sum())
    lead = (dh["icu_in"] - dh["t0"]).dt.total_seconds() / 3600
    pre_icu = lead > 3
    f["onset_gt3h_before_icu"] = int(pre_icu.sum())
    f["year_min"], f["year_max"] = int(dh["year"].min()), int(dh["year"].max())
    f["early_icu_discharge"], f["missing_weight"] = int(dh["early_icu_discharge"].sum()), int(dh["weight"].isna().sum())
    f["transfer_in"] = int(dh["er_transfer_in"].sum())
    f["code_within_3d_pulmonary"] = int(((dh["pulm"] == 1) & dh["pneu_near"]).sum())
    f["code_within_3d_abdominal"] = int(((dh["pulm"] == 0) & dh["abd_near"]).sum())
    f["gcs_assessed"] = int(dh["gcs_min"].notna().sum())
    # numbers quoted in Supplementary Table 1 (deviations from the analysis plan)
    f["sepsis3_baseline0"] = int(sofa["sepsis3_base0"].sum())                 # onset candidates meeting Sepsis-3 with baseline 0 for all
    f["k85_only_not_abdominal"] = int(s5["k85_only"].sum())                   # only abdominal code is acute pancreatitis
    f["early_icu_discharge_with_charted_24h"] = int((dh["early_icu_discharge"].astype(bool) & dh["ch24_on"].notna()).sum())
    import glob
    v = pd.concat([pd.read_csv(glob.glob(str(ROOT / "data_raw" / f"dt_{b}_내원_*.csv"))[0], dtype=str, encoding="utf-8-sig",
                               usecols=["내원식별자", "퇴원형태"]) for b in ("1783", "1784")]).drop_duplicates("내원식별자")
    disp = dh["visit"].map(v.set_index("내원식별자")["퇴원형태"])               # discharge disposition of the index admission
    f["discharge_disposition_missing"] = int(disp.isna().sum())
    f["discharge_in_extremis_coded"] = int((disp == "Hopeless Discharge").sum())
    f["discharge_transfer_coded"] = int((disp == "이송").sum())
    pd.DataFrame([f]).T.rename(columns={0: "n"}).to_csv(TAB / "ms_hospital_flow.csv", encoding="utf-8-sig")
    return f


def mimic_flow_numbers():
    icu = pd.read_csv(MIMIC_SRC / "icu/icustays.csv.gz", usecols=["subject_id", "intime"], parse_dates=["intime"])
    icu = icu.sort_values("intime").drop_duplicates("subject_id")
    pat = pd.read_csv(MIMIC_SRC / "hosp/patients.csv.gz", usecols=["subject_id", "anchor_age", "anchor_year"])
    c = icu.merge(pat, on="subject_id")
    n_first = len(c)
    n_adult = int(((c["anchor_age"] + c["intime"].dt.year - c["anchor_year"]) >= 18).sum())
    t = (OUT / "mimic_cohort_summary.txt").read_text(encoding="utf-8")
    num = lambda pat_: int(re.search(pat_, t).group(1).replace(",", ""))
    f = dict(first_icu_stays=n_first, adults=n_adult, with_code=num(r"candidates[^\n]*: ([\d,]+)"), suspected=num(r"suspected infection[^\n]*: ([\d,]+)"),
             sepsis3=num(r"Sepsis-3[^\n]*: ([\d,]+)"), pulmonary_coded=num(r"'pulmonary': (\d+), 'abdominal'"), abdominal_coded=num(r"'abdominal': (\d+), 'both'"),
             both=num(r"'both': (\d+)"), x_covid=num(r"excluded x_covid: ([\d,]+)"), x_dialysis=num(r"excluded x_dialysis: ([\d,]+)"),
             x_transplant=num(r"excluded x_transplant: ([\d,]+)"), x_early_death=num(r"excluded x_early_death: ([\d,]+)"), eligible=num(r"eligible: ([\d,]+)"),
             eligible_pulmonary=num(r"eligible: [\d,]+ \(\{'pulmonary': (\d+)"), eligible_abdominal=num(r"eligible: [\d,]+ \(\{'pulmonary': \d+, 'abdominal': (\d+)"))
    pd.DataFrame([f]).T.rename(columns={0: "n"}).to_csv(TAB / "ms_mimic_flow.csv", encoding="utf-8-sig")
    return f


# ------------------------------------------------------------------ figures
def box(ax, x, y, w, h, text, bold=False):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec=MUTED, lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=8, color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, shrinkA=0, shrinkB=0))


def figure_mimic_flow(f):
    fig, ax = plt.subplots(figsize=(7.2, 8.6))
    ax.set_xlim(0, 10), ax.set_ylim(0.9, 12.2), ax.axis("off")
    W, H, xm, xr, WS = 5.2, 0.95, 2.8, 7.85, 4.1
    ys = [11.5, 9.7, 7.9, 5.9, 3.5]
    box(ax, xm, ys[0], W, H, f"First ICU stay of each adult (age ≥ 18 years)\nin MIMIC-IV version 3.1\nn = {f['adults']:,}")
    box(ax, xm, ys[1], W, H, f"Pulmonary or intra-abdominal diagnosis code\nin the hospital admission\nn = {f['with_code']:,}")
    box(ax, xm, ys[2], W, H, f"Suspected infection with onset from 48 h before\nto 24 h after ICU admission\nn = {f['suspected']:,}")
    box(ax, xm, ys[3], W, H, f"Sepsis-3 (SOFA increase ≥ 2)\nn = {f['sepsis3']:,}")
    box(ax, xm, ys[4], W, H, f"MIMIC-IV cohort\nn = {f['eligible']:,}", bold=True)
    n_ex = f["sepsis3"] - f["both"] - f["eligible"]
    side = [f"No such code\nn = {f['adults'] - f['with_code']:,}", f"No suspected infection in the window\nn = {f['with_code'] - f['suspected']:,}",
            f"SOFA increase < 2\nn = {f['suspected'] - f['sepsis3']:,}",
            f"Codes of both sources  n = {f['both']:,}\nCOVID-19  n = {f['x_covid']:,}\nMaintenance dialysis  n = {f['x_dialysis']:,}\n"
            f"Organ transplantation  n = {f['x_transplant']:,}\nDeath within 24 h of ICU admission  n = {f['x_early_death']:,}\n"
            f"(the last four overlap: {n_ex:,} patients)"]
    for i, t in enumerate(side):
        ym = (ys[i] + ys[i + 1]) / 2
        arrow(ax, xm, ys[i] - H / 2, xm, ys[i + 1] + H / 2)
        box(ax, xr, ym, WS, 0.42 + 0.3 * t.count("\n"), t)
        arrow(ax, xm, ym, xr - WS / 2, ym)
    for g, x, key in (("pulmonary", xm - 1.35, "eligible_pulmonary"), ("abdominal", xm + 1.35, "eligible_abdominal")):
        arrow(ax, xm, ys[4] - H / 2, x, 2.05)
        box(ax, x, 1.55, 2.5, 0.95, f"{NAME[g]}\nn = {f[key]:,}")
        ax.add_patch(plt.Rectangle((x - 1.25, 2.05 - 0.08), 2.5, 0.08, fc=COL[g], ec="none"))
    save(fig, "FigureS3_flow_mimic")


def figure2(panels):
    """Step histograms; denominators are all patients with the exposure, values above 150 mL/kg are not drawn (shares saved for the legend)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), sharey=True)
    bins = np.arange(0, 155, 5)
    notes = []
    for ax, (title, xlab, d, x) in zip(axes, panels):
        for j, g in enumerate(("pulmonary", "abdominal")):
            v = x[d["pulm"] == (1 if g == "pulmonary" else 0)].dropna()
            notes.append(dict(panel=title[0], source=g, n_with_exposure=len(v), n_above_150=int((v > 150).sum()), pct_above_150=(v > 150).mean() * 100))
            dens = np.histogram(v[v <= 150], bins=bins)[0] / len(v) * 100
            ax.step(np.append(bins[:-1], bins[-1]), np.append(dens, dens[-1]), where="post", color=COL[g], lw=1.5, ls=LS[g])
            ax.axvline(v.median(), color=COL[g], lw=0.8, ls=":")
            ax.plot([0.47, 0.56], [0.94 - 0.2 * j] * 2, color=COL[g], lw=1.5, ls=LS[g], transform=ax.transAxes, clip_on=False)
            ax.text(0.59, 0.94 - 0.2 * j, f"{NAME[g]}\nmedian {v.median():.0f}", transform=ax.transAxes, ha="left", va="center", fontsize=7, color=INK, linespacing=1.2)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.set_xlabel(xlab)
        ax.yaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
        ax.set_xlim(0, 150), ax.set_xticks([0, 30, 60, 90, 120, 150])
    axes[0].set_ylabel("Patients per 5 mL/kg interval (%)")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "Figure2_fluid_volume_by_source")
    pd.DataFrame(notes).to_csv(TAB / "ms_figure2_notes.csv", index=False, encoding="utf-8-sig")


def figure3(curves):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    lo = min(c["lo"].min() for _, _, c in curves)
    hi = max(c["hi"].max() for _, _, c in curves)
    for ax, (title, xlab, cur) in zip(axes, curves):
        for g in ("pulmonary", "abdominal"):
            d = cur[cur["source"] == g]
            ax.fill_between(d["fluid_ml_kg"], d["lo"], d["hi"], color=COL[g], alpha=0.15, lw=0)
            ax.plot(d["fluid_ml_kg"], d["mean_vfd28"], color=COL[g], lw=1.8, ls=LS[g], label=NAME[g])
        for x in (30, 60):
            ax.axvline(x, color="#999999", lw=0.6, ls=":")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.set_xlabel(xlab)
        ax.yaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
        ax.set_xlim(0, max(125, cur["fluid_ml_kg"].max() + 3))
        ax.set_ylim(np.floor(lo) - 1, min(28, np.ceil(hi) + 1))
    axes[0].set_ylabel("Adjusted mean ventilator-free days to day 28")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left", handlelength=2.6)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "Figure3_adjusted_vfd_by_fluid_and_source")


def forest(rows, name, xlim=(0.35, 2.9), width=7.2):
    """rows: ("head", text) or ("row", label, n, (est, lo, hi) pulmonary, same abdominal, same ratio, p_interaction)."""
    n = len(rows)
    fig = plt.figure(figsize=(width, 0.235 * n + 1.05))
    gs = fig.add_gridspec(1, 5, width_ratios=[3.9, 1.1, 1.1, 1.1, 0.75], wspace=0.09)
    ax_l, ax_p = fig.add_subplot(gs[0]), fig.add_subplot(gs[4])
    axes = [fig.add_subplot(gs[i]) for i in (1, 2, 3)]
    y = np.arange(n)[::-1]
    for ax in (ax_l, ax_p):
        ax.set_xlim(0, 1), ax.set_ylim(-0.7, n - 0.3), ax.axis("off")
    ax_l.set_title("n", fontsize=7.5, color=INK, pad=3, loc="right")
    ax_p.set_title("P for\ninteraction", fontsize=7.5, color=INK, pad=3, linespacing=1.1)
    spec = [("Pulmonary", COL["pulmonary"], MK["pulmonary"]), ("Intra-abdominal", COL["abdominal"], MK["abdominal"]), ("Ratio", INK, "D")]
    for ax, (ttl, col, mk) in zip(axes, spec):
        ax.set_xscale("log"), ax.set_xlim(*xlim), ax.set_ylim(-0.7, n - 0.3)
        ax.axvline(1, color="#999999", lw=0.7)
        ax.set_xticks([0.5, 1, 2]), ax.set_xticklabels(["0.5", "1", "2"]), ax.minorticks_off()
        ax.set_yticks([]), ax.spines["left"].set_visible(False)
        ax.set_title(ttl, fontsize=7.5, color=INK, pad=3)
        ax.set_xlabel("Odds ratio" if ttl != spec[2][0] else "Ratio of odds ratios", fontsize=7.5)
    for yi, r in zip(y, rows):
        if r[0] == "head":
            ax_l.text(0.0, yi, r[1], ha="left", va="center", fontsize=8, fontweight="bold", color=INK)
            continue
        _, label, n_, p_, a_, r_, pint = r
        ax_l.text(0.03, yi, label, ha="left", va="center", fontsize=7.5, color=INK)
        ax_l.text(1.0, yi, f"{int(n_):,}", ha="right", va="center", fontsize=7.5, color=INK)
        ax_p.text(0.5, yi, "" if pint is None or not np.isfinite(pint) else ("< 0.001" if pint < 0.001 else f"{pint:.3f}"), ha="center", va="center", fontsize=7.5, color=INK)
        for ax, est, (_, col, mk) in zip(axes, (p_, a_, r_), spec):
            if est is None or not np.isfinite(est[0]):
                continue
            e, lo, hi = est
            ax.plot([max(lo, xlim[0]), min(hi, xlim[1])], [yi, yi], color=col, lw=1.1, solid_capstyle="butt")
            if lo < xlim[0]:
                ax.plot(xlim[0] * 1.03, yi, marker="<", ms=3.5, color=col, clip_on=False)
            if hi > xlim[1]:
                ax.plot(xlim[1] / 1.03, yi, marker=">", ms=3.5, color=col, clip_on=False)
            ax.plot(e, yi, marker=mk, ms=4.2, color=col, mec="white", mew=0.5)
    save(fig, name)


def est3(res, label, group):
    w = res[(res["label"] == label) & (res["group"] == group)]
    if len(w) != 1:
        return None
    w = w.iloc[0]
    return (float(w["est"]), float(w["lo"]), float(w["hi"]))


def frow(res, label, show):
    w = res[res["label"] == label]
    assert len(w), f"model not found: {label}"
    return ("row", show, int(w["n"].iloc[0]), est3(res, label, "pulmonary"), est3(res, label, "abdominal"),
            est3(res, label, "ratio pulmonary/abdominal"), float(w["p_interaction"].iloc[0]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    P = load_module("primary", "10_primary_analysis.py")
    M22 = load_module("mimic22", "22_mimic_analysis.py")
    S7 = load_module("stage7", "00_stage7_tables_figures.py")
    plt.rcParams.update(STYLE)
    FIG.mkdir(exist_ok=True)

    dh, dm = P.load(), M22.load()
    print(f"hospital n = {len(dh):,}; MIMIC-IV n = {len(dm):,}")

    # ---- crude outcomes
    pd.DataFrame(outcome_rows(dh, "hospital") + outcome_rows(dm, "mimic")).to_csv(TAB / "ms_outcomes_crude.csv", index=False, encoding="utf-8-sig")

    # ---- crude fluid volumes
    allh, allm = pd.Series(True, index=dh.index), pd.Series(True, index=dm.index)
    hx = [("onset to 24 h", dh["vol24"] / dh["weight"]), ("onset to 6 h", dh["vol6"] / dh["weight"]), ("first 24 ICU hours", dh["vol24_icu"] / dh["weight"])]
    mx = [("first 24 ICU hours", dm["vol24"] / dm["weight"]), ("first 6 ICU hours", dm["vol6"] / dm["weight"]),
          ("first 24 ICU hours plus pre-admission entry", (dm["vol24"] + dm["pre_ml"]) / dm["weight"])]
    fl = pd.DataFrame(fluid_rows(dh, "hospital", hx, [("all", allh), ("Mokdong", dh["hosp2"] == 0), ("Seoul", dh["hosp2"] == 1)])
                      + fluid_rows(dm, "mimic", mx, [("all", allm)]))
    fl.to_csv(TAB / "ms_fluid_crude.csv", index=False, encoding="utf-8-sig")
    pr = pd.read_csv(TAB / "results_practice_fluid_by_source.csv")
    chk = pr[(pr["exposure"] == "fluid24") & (pr["stratum"] == "overall")].iloc[0]
    mine = fl[(fl["cohort"] == "hospital") & (fl["exposure"] == "onset to 24 h") & (fl["stratum"] == "all")].iloc[0]
    assert abs(chk["median_pulmonary"] - mine["median_pulm"]) < 1e-9 and abs(chk["median_abdominal"] - mine["median_abd"]) < 1e-9, "crude medians differ from script 10"
    prm = pd.read_csv(TAB / "mimic_results_practice_fluid_by_source.csv")
    chk = prm[(prm["exposure"] == "fluid24") & (prm["stratum"] == "overall")].iloc[0]
    mine = fl[(fl["cohort"] == "mimic") & (fl["exposure"] == "first 24 ICU hours")].iloc[0]
    assert abs(chk["median_pulmonary"] - mine["median_pulm"]) < 1e-9 and abs(chk["median_abdominal"] - mine["median_abd"]) < 1e-9, "crude medians differ from script 22"
    print(fl.round(1).to_string(index=False))

    mimic_baseline(dm)
    flow = mimic_flow_numbers()
    assert flow["eligible"] == len(dm) and flow["eligible_pulmonary"] == int(dm["pulm"].sum())
    print("MIMIC flow:", flow)

    # ---- Figure 1 and Figures S1, S2 (numbered by first mention in the text; S3 = MIMIC-IV flow): stage-7 drawings, re-rendered in the manuscript font and file names
    names = {"figure1_flow": "Figure1_flow_hospital", "figureS1_sofa_components": "FigureS1_sofa_components", "figureS2_patients_per_year": "FigureS2_patients_per_year"}
    S7.save = lambda fig, nm: save(fig, names[nm])
    plt.rcParams.update(STYLE)
    pre, sofa, s5 = pd.read_pickle(OUT / "cohort_prelim.pkl"), pd.read_pickle(OUT / "cohort_sofa.pkl"), pd.read_pickle(OUT / "cohort_stage5.pkl").set_index("pid")
    d7 = pd.read_pickle(OUT / "analysis_baseline.pkl").set_index("pid")
    assert S7.figure1(pre, sofa, s5) == len(dh)
    hflow = hospital_flow_numbers(pre, sofa, s5, dh)
    assert hflow["eligible"] == len(dh) and hflow["eligible_pulmonary"] == int(dh["pulm"].sum())
    print("hospital flow:", hflow)
    S7.figure_s1(d7), S7.figure_s2(d7)
    figure_mimic_flow(flow)

    # ---- Figure 2
    figure2([("A  Hospital cohort", "Sepsis onset to 24 h (mL/kg)", dh, hx[0][1]), ("B  Hospital cohort", "First 24 ICU hours (mL/kg)", dh, hx[2][1]),
             ("C  MIMIC-IV", "First 24 ICU hours (mL/kg)", dm, mx[0][1])])
    print(pd.read_csv(TAB / "ms_figure2_notes.csv").round(1).to_string(index=False))

    # ---- Figure 3
    figure3([("A  Hospital cohort (primary)", "Sepsis onset to 24 h (mL/kg)", pd.read_csv(TAB / "results_curve_vfd28_by_source.csv")),
             ("B  Hospital cohort (post hoc)", "First 24 ICU hours (mL/kg)", pd.read_csv(TAB / "posthoc_icuanchor_curve_vfd28_by_source.csv")),
             ("C  MIMIC-IV", "First 24 ICU hours (mL/kg)", pd.read_csv(TAB / "mimic_results_curve_vfd28_by_source.csv"))])

    # ---- Figure 4 (exposure definitions) and Figure S4 (subgroups)
    rh, rm = pd.read_csv(TAB / "results_models.csv"), pd.read_csv(TAB / "mimic_results_models.csv")
    f4 = [("head", "Hospital cohort"),
          frow(rh, "Primary: VFD-28, proportional odds", "Onset to 24 h, charted intake (primary)"),
          frow(rh, "Exposure: order-based volume (Amendment 1)", "Onset to 24 h, order-based volume"),
          frow(rh, "Exposure: original definition (crystalloid >= 250 mL + albumin)", "Onset to 24 h, crystalloid and albumin only"),
          frow(rh, "Exposure per kg ideal body weight", "Onset to 24 h, per kg predicted weight"),
          frow(rh, "Exposure 0-6 h", "Onset to 6 h (20 vs 10 mL/kg)"),
          frow(rh, "Exposure: charted intake in first 24 ICU hours (T0 = ICU admission, exposure only)", "First 24 ICU hours"),
          ("head", "MIMIC-IV"),
          frow(rm, "MIMIC-IV primary: VFD-28, proportional odds (IV volume, first 24 ICU hours)", "First 24 ICU hours (main)"),
          frow(rm, "Exposure: ICU volume plus pre-admission lump sum", "First 24 ICU hours + pre-admission entry"),
          frow(rm, "Exposure: no charted IV input counted as 0 mL", "No charted input counted as 0 mL"),
          frow(rm, "ICU stay >= 24 h only", "ICU stay of 24 h or longer only"),
          frow(rm, "Exposure 0-6 h (ICU)", "First 6 ICU hours (20 vs 10 mL/kg)")]
    forest(f4, "Figure4_forest_exposure_definitions")

    def subs(res, pairs):
        out = []
        for name, levels in pairs:
            for lev, show in levels:
                out.append(frow(res, f"{name}: {lev}", show))
        return out

    s4 = [("head", "Hospital cohort (fluid volume, onset to 24 h)"), frow(rh, "Primary: VFD-28, proportional odds", "All patients")]
    s4 += subs(rh, [("Hospital", [("Mokdong", "Mokdong Hospital"), ("Seoul", "Seoul Hospital")]),
                    ("Septic shock at T0", [("yes", "Septic shock"), ("no", "No septic shock")]),
                    ("Invasive ventilation at T0", [("yes", "Invasive ventilation at onset"), ("no", "No invasive ventilation at onset")]),
                    ("Baseline PaO2/FiO2", [("< 200", "PaO2/FiO2 < 200 mm Hg"), (">= 200", "PaO2/FiO2 ≥ 200 mm Hg")]),
                    ("Chronic heart failure", [("yes", "Chronic heart failure"), ("no", "No chronic heart failure")]),
                    ("Chronic kidney disease", [("yes", "Chronic kidney disease"), ("no", "No chronic kidney disease")]),
                    ("Age", [(">= 75", "Age ≥ 75 years"), ("< 75", "Age < 75 years")])])
    s4 += [("head", "MIMIC-IV (fluid volume, first 24 ICU hours)"),
           frow(rm, "MIMIC-IV primary: VFD-28, proportional odds (IV volume, first 24 ICU hours)", "All patients")]
    s4 += subs(rm, [("Septic shock at ICU admission", [("yes", "Septic shock"), ("no", "No septic shock")]),
                    ("Invasive ventilation at ICU admission", [("yes", "Invasive ventilation at admission"), ("no", "No invasive ventilation at admission")]),
                    ("Chronic heart failure", [("yes", "Chronic heart failure"), ("no", "No chronic heart failure")]),
                    ("Chronic kidney disease", [("yes", "Chronic kidney disease"), ("no", "No chronic kidney disease")]),
                    ("Age", [(">= 75", "Age ≥ 75 years"), ("< 75", "Age < 75 years")])])
    forest(s4, "FigureS4_forest_subgroups", xlim=(0.2, 5.0))
    print("done")


if __name__ == "__main__":
    main()
