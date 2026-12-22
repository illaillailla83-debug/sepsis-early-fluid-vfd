"""Stage 7: tables and figures that do NOT relate exposure to outcome (SAP Amendment 3, item 9).

Produced now: Figure 1 (flow), Figure 2 (24-h fluid volume by source; descriptive co-primary aim, crude), Figure S1 (organ
dysfunction by source), Figure S2 (patients per year), Table 1 (baseline), Table 2 (fluid volume by source, crude),
Table S1 (missing data), Table S2 (cohort under alternative definitions).
Not produced: any table or figure of VFD-28, mortality or other outcomes, and any adjusted model.
All numbers are provisional until the chart validation of infection source is complete.
Outputs: tables/*.csv, figures/*.png and *.pdf (aggregates only).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, TAB, FIG = ROOT / "data_derived", ROOT / "tables", ROOT / "figures"
COL = {"pulmonary": "#0072B2", "abdominal": "#D55E00"}   # Okabe-Ito blue / vermillion
NAME = {"pulmonary": "Pulmonary", "abdominal": "Intra-abdominal"}
HOSP = {"목동병원": "Mokdong", "서울병원": "Seoul"}
INK, MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mi(x):
    x = x.dropna()
    return f"{x.median():.1f} ({x.quantile(.25):.1f}–{x.quantile(.75):.1f})" if len(x) else ""


def npct(x):
    x = x.astype(float)
    return f"{int(x.sum()):,} ({x.mean() * 100:.1f})"


def smd(x, g):
    a, b = x[g].astype(float), x[~g].astype(float)
    s = np.sqrt((a.var() + b.var()) / 2)
    return f"{(a.mean() - b.mean()) / s:.2f}" if s > 0 else ""


def box(ax, x, y, w, h, text, fc="white", bold=False):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=MUTED, lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=8, color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, shrinkA=0, shrinkB=0))


def figure1(pre, sofa, s5):
    n_scr, n_t0 = len(pre), int(pre["t0"].notna().sum())
    n_s3 = int(sofa["sepsis3"].sum())
    src = s5["source"].value_counts()
    cur = s5[s5["source"].isin(["pulmonary", "abdominal"])]
    ex = []
    for lab, c in (("COVID-19", "x_covid"), ("Maintenance dialysis", "x_dialysis"), ("Organ transplantation", "x_transplant"), ("Death within 24 h of onset", "x_early_death")):
        ex.append((lab, int(cur[c].sum())))
        cur = cur[~cur[c]]
    fig, ax = plt.subplots(figsize=(7.2, 8.6))
    ax.set_xlim(0, 10), ax.set_ylim(0, 12.2), ax.axis("off")
    W, H, xm, xr = 5.6, 0.95, 3.0, 8.05
    ys = [11.5, 9.7, 7.9, 5.9, 3.5]
    box(ax, xm, ys[0], W, H, f"First ICU admission in the study period,\nage ≥ 19 years, two hospitals (2019–2026)\nn = {n_scr:,}")
    box(ax, xm, ys[1], W, H, f"Suspected infection with onset from 48 h before\nto 24 h after ICU admission\nn = {n_t0:,}")
    box(ax, xm, ys[2], W, H, f"Sepsis-3 (SOFA increase ≥ 2)\nn = {n_s3:,}")
    box(ax, xm, ys[3], W, H, f"Pulmonary or intra-abdominal source\nn = {int(src['pulmonary'] + src['abdominal']):,}")
    box(ax, xm, ys[4], W, H, f"Study cohort\nn = {len(cur):,}", bold=True)
    side = [f"No suspected infection in the window\nn = {n_scr - n_t0:,}", f"SOFA increase < 2\nn = {n_t0 - n_s3:,}",
            f"Other or no coded source  n = {int(src['neither']):,}\nBoth sources  n = {int(src['both']):,}",
            "\n".join(f"{lab}  n = {n:,}" for lab, n in ex)]
    for i, t in enumerate(side):
        ym = (ys[i] + ys[i + 1]) / 2
        arrow(ax, xm, ys[i] - H / 2, xm, ys[i + 1] + H / 2)
        hh = 0.42 + 0.3 * t.count("\n")
        box(ax, xr, ym, 3.7, hh, t)
        arrow(ax, xm, ym, xr - 1.85, ym)
    for g, x in (("pulmonary", 1.55), ("abdominal", 4.45)):
        k = cur[cur["source"] == g]
        arrow(ax, xm, ys[4] - H / 2, x, 2.05)
        box(ax, x, 1.4, 2.7, 1.3, f"{NAME[g]}\nn = {len(k):,}\nMokdong {int((k['hospital'] == '목동병원').sum()):,}\nSeoul {int((k['hospital'] == '서울병원').sum()):,}")
        ax.add_patch(plt.Rectangle((x - 1.35, 2.05 - 0.08), 2.7, 0.08, fc=COL[g], ec="none"))
    save(fig, "figure1_flow")
    return len(cur)


def figure2(d):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    bins = np.arange(0, 205, 5)
    for ax, (h, hn) in zip(axes, HOSP.items()):
        for g in ("pulmonary", "abdominal"):
            x = d.loc[(d["hospital"] == h) & (d["source"] == g), "ch24_on_kg"].dropna()
            dens = np.histogram(x, bins=bins)[0] / len(x)
            ax.step(np.append(bins[:-1], bins[-1]), np.append(dens, dens[-1]) * 100, where="post", color=COL[g], lw=1.6)
            med = x.median()
            ax.axvline(med, color=COL[g], lw=0.9, ls=(0, (3, 2)))
            ax.text(0.60, 0.95 if g == "pulmonary" else 0.80, f"{NAME[g]}\nn = {len(x):,}, median {med:.0f}", transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK)
            ax.plot([0.565], [0.925 if g == "pulmonary" else 0.775], marker="s", ms=5, color=COL[g], transform=ax.transAxes, clip_on=False)
        ax.set_title(hn, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("Intravenous intake, onset to 24 h (mL/kg)")
        ax.yaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
        ax.set_xlim(0, 200)
    axes[0].set_ylabel("Patients per 5 mL/kg interval (%)")
    save(fig, "figure2_fluid_by_source")


def figure_s1(d):
    comp = [("s_resp", "Respiratory"), ("s_cv", "Cardiovascular"), ("s_cns", "Central nervous"), ("s_renal", "Renal"), ("s_liver", "Hepatic"), ("s_coag", "Coagulation")]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for i, (c, lab) in enumerate(comp):
        y = len(comp) - 1 - i
        v = {g: (d.loc[d["source"] == g, c].dropna() >= 2).mean() * 100 for g in COL}
        ax.plot(list(v.values()), [y, y], color=GRID, lw=2, zorder=1)
        for g in COL:
            ax.scatter(v[g], y, s=42, color=COL[g], edgecolor="white", linewidth=1.2, zorder=3, label=NAME[g] if i == 0 else None)
            ax.text(v[g] + (2.2 if v[g] >= min(v.values()) + 0.01 else -2.2), y, f"{v[g]:.0f}", va="center", ha="left" if v[g] >= min(v.values()) + 0.01 else "right", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(comp))), ax.set_yticklabels([c[1] for c in comp][::-1])
    ax.set_xlim(0, 100), ax.set_xlabel("Patients with component score ≥ 2 (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "figureS1_sofa_components")


def figure_s2(d):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    yrs = list(range(2019, 2026))
    for ax, (h, hn) in zip(axes, HOSP.items()):
        for g in COL:
            n = d[(d["hospital"] == h) & (d["source"] == g)].groupby("yr").size().reindex(yrs).fillna(0)
            ax.plot(yrs, n.values, color=COL[g], lw=1.8, marker="o", ms=4, mec="white", mew=0.8)
            ax.text(yrs[-1] + 0.15, n.values[-1], NAME[g], color=INK, fontsize=7.5, va="center")
        ax.set_title(hn, loc="left", fontsize=9, color=INK), ax.set_xlabel("Year of ICU admission (20xx)")
        ax.set_xlim(2018.7, 2027.6), ax.set_xticks(yrs), ax.set_xticklabels([str(y)[2:] for y in yrs]), ax.set_ylim(0, None)
        ax.yaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
    axes[0].set_ylabel("Patients (n)")
    save(fig, "figureS2_patients_per_year")


def tables(d, s5):
    g = d["source"] == "pulmonary"
    rows = [("n", f"{int(g.sum()):,}", f"{int((~g).sum()):,}", "", "")]

    def c(label, col):
        rows.append((label, mi(d.loc[g, col]), mi(d.loc[~g, col]), smd(d[col], g), f"{d[col].isna().mean() * 100:.1f}"))

    def b(label, ser):
        rows.append((label, npct(ser[g]), npct(ser[~g]), smd(ser, g), "0.0"))

    def head(label):
        rows.append((label, "", "", "", ""))

    c("Age, years", "age"), b("Male sex", d["male"]), c("Body weight, kg", "weight"), c("Body-mass index, kg/m²", "bmi"), b("Seoul Hospital", d["hospital_seoul"])
    head("Admission route")
    for k, lab in (("ED", "Emergency department"), ("ward", "Ward"), ("OR", "Operating room")):
        b("  " + lab, d["route"] == k)
    b("Transferred from another institution (ED code)", d["er_transfer_in"])
    head("Comorbidity")
    c("  Charlson comorbidity index", "charlson")
    for k, lab in (("cc_chf", "Heart failure"), ("cc_cpd", "Chronic pulmonary disease"), ("cc_renal", "Chronic kidney disease"), ("cc_cancer", "Malignancy (non-metastatic)"), ("cc_metastatic", "Metastatic solid tumour"), ("cc_cvd", "Cerebrovascular disease")):
        b("  " + lab, d[k])
    b("  Diabetes", d["cc_dm"] | d["cc_dm_cc"]), b("  Liver disease", d["cc_liver_mild"] | d["cc_liver_severe"])
    head("Severity at onset")
    c("  SOFA score (worst, −48 to +24 h)", "sofa_max"), c("  Lactate, mmol/L", "lactate_t0"), c("  Lowest mean arterial pressure, mm Hg", "mbp_min")
    b("  Vasopressor", d["vaso_any"]), b("  Septic shock (vasopressor and lactate > 2)", d["shock"])
    c("  Lowest PaO2/FiO2, mm Hg", "pf_min"), c("  Lowest Glasgow Coma Scale", "gcs_min")
    c("  Highest heart rate, /min", "hr_max"), c("  Highest respiratory rate, /min", "rr_max"), c("  Highest temperature, °C", "temp_max")
    head("Respiratory support at onset")
    for k, lab in (("none/low-flow", "None or low-flow oxygen"), ("HFNC", "High-flow nasal cannula"), ("NIV", "Non-invasive ventilation"), ("invasive", "Invasive ventilation")):
        b("  " + lab, d["resp_t0"] == k)
    head("Laboratory values")
    for k, lab in (("creatinine", "Creatinine, mg/dL"), ("bilirubin", "Total bilirubin, mg/dL"), ("platelet", "Platelets, ×10³/µL"), ("albumin", "Albumin, g/dL"), ("hb", "Haemoglobin, g/dL"), ("wbc", "White-cell count, ×10³/µL"), ("crp", "C-reactive protein, mg/dL")):
        c("  " + lab, k)
    head("Treatment")
    c("  Onset to first antibiotic, h", "abx_delay_h"), b("  Any operation within 24 h of onset", d["surgery_24h"]), b("  Abdominal operation within 12 h of onset", d["source_control_12h"]), b("  Blood products within 24 h", d["blood_any_24h"])
    pd.DataFrame(rows, columns=["Characteristic", "Pulmonary", "Intra-abdominal", "SMD", "Missing, %"]).to_csv(TAB / "table1_baseline.csv", index=False, encoding="utf-8-sig")

    r2 = []
    strata = [("All patients", pd.Series(True, index=d.index))] + [(f"{hn} Hospital", d["hospital"] == h) for h, hn in HOSP.items()] + \
             [("Septic shock", d["shock"]), ("No septic shock", ~d["shock"])] + [(str(y), d["yr"] == y) for y in sorted(d["yr"].unique())]
    for lab, m in strata:
        row = {"Stratum": lab}
        for grp in ("pulmonary", "abdominal"):
            k = d[m & (d["source"] == grp)]
            row[f"{NAME[grp]}, n"] = f"{len(k):,}"
            row[f"{NAME[grp]}: 24 h, mL"] = mi(k["ch24_on"]).replace(".0", "")
            row[f"{NAME[grp]}: 24 h, mL/kg"] = mi(k["ch24_on_kg"])
            row[f"{NAME[grp]}: 6 h, mL/kg"] = mi(k["ch6_on_kg"])
        a, bb = d.loc[m & g, "ch24_on_kg"].dropna(), d.loc[m & ~g, "ch24_on_kg"].dropna()
        rng = np.random.default_rng(20261204)
        bs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(bb, len(bb))) for _ in range(2000)]
        row["Difference in medians, 24 h mL/kg (95% CI)"] = f"{a.median() - bb.median():.1f} ({np.percentile(bs, 2.5):.1f} to {np.percentile(bs, 97.5):.1f})"
        r2.append(row)
    pd.DataFrame(r2).to_csv(TAB / "table2_fluid_by_source_crude.csv", index=False, encoding="utf-8-sig")

    miss = [("Body weight", "weight"), ("Charted 24-h intravenous intake", "ch24_on"), ("Charted 6-h intravenous intake", "ch6_on"), ("Lactate within 6 h of onset", "lactate_t0"), ("PaO2/FiO2 (respiratory SOFA)", "s_resp"),
            ("Glasgow Coma Scale", "s_cns"), ("Mean arterial pressure", "mbp_min"), ("Creatinine", "creatinine"), ("Total bilirubin", "bilirubin"), ("Platelets", "platelet"), ("Albumin", "albumin"),
            ("C-reactive protein", "crp"), ("Body-mass index", "bmi"), ("Norepinephrine dose (charted)", "norepi_dose")]
    pd.DataFrame([{"Variable": lab, **{f"{hn}, {NAME[s]}": f"{d.loc[(d['hospital'] == h) & (d['source'] == s), col].isna().mean() * 100:.1f}" for h, hn in HOSP.items() for s in COL},
                   "All": f"{d[col].isna().mean() * 100:.1f}"} for lab, col in miss]).to_csv(TAB / "tableS1_missing_data_pct.csv", index=False, encoding="utf-8-sig")

    e = s5[s5["eligible"]]
    alt = [("Primary definition (Amendment 3)", e), ("Qualifying code registered within 3 days of onset", e[((e["source"] == "pulmonary") & e["pneu_near"]) | ((e["source"] == "abdominal") & e["abd_near"])]),
           ("Sepsis-3 without the CNS component", e[e["sepsis3_nocns"]]), ("Excluding ICU discharge alive within 24 h of onset", e[~e["early_icu_discharge"]]),
           ("Excluding missing body weight", e[~e["x_weight"]]), ("Original rules (both of the above)", e[~e["early_icu_discharge"] & ~e["x_weight"]]), ("Excluding transfers from another institution", e[~e["er_transfer_in"]])]
    pd.DataFrame([{"Definition": lab, "Total": f"{len(k):,}", "Pulmonary": f"{int((k['source'] == 'pulmonary').sum()):,}", "Intra-abdominal": f"{int((k['source'] == 'abdominal').sum()):,}"} for lab, k in alt]).to_csv(TAB / "tableS2_alternative_definitions.csv", index=False, encoding="utf-8-sig")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    TAB.mkdir(exist_ok=True), FIG.mkdir(exist_ok=True)
    pre, sofa, s5 = pd.read_pickle(OUT / "cohort_prelim.pkl"), pd.read_pickle(OUT / "cohort_sofa.pkl"), pd.read_pickle(OUT / "cohort_stage5.pkl").set_index("pid")
    d = pd.read_pickle(OUT / "analysis_baseline.pkl").set_index("pid")
    n = figure1(pre, sofa, s5)
    assert n == len(d), (n, len(d))
    figure2(d), figure_s1(d), figure_s2(d), tables(d, s5)
    for f in ("table2_fluid_by_source_crude", "tableS1_missing_data_pct", "tableS2_alternative_definitions"):
        print("\n" + f), print(pd.read_csv(TAB / f"{f}.csv", encoding="utf-8-sig").to_string(index=False))
    x = d["ch24_on_kg"]
    print("\nfig2: values clipped at 200 mL/kg:", int((x > 200).sum()), "| missing exposure:", int(x.isna().sum()))


if __name__ == "__main__":
    main()
