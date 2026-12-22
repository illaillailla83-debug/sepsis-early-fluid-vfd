"""Stage 3, time-series bundle: integrity, linkage to the base bundle, and fill rates of the key columns.

Prints aggregates only (counts, shares, code/label frequencies); never prints patient rows or free text.
Output also saved to data_derived/stage3_series_check.txt.
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
L = []
PART = {"1781": 1, "1792": 1, "1793": 1, "1794": 1, "1795": 1, "1782": 2, "1796": 2, "1797": 2, "1798": 2, "1799": 2}
BASE = {1: "1783", 2: "1784"}


def say(s=""):
    L.append(str(s))
    print(s, flush=True)


def base_visits():
    """내원식별자 -> part, from the base bundle (all visits within -365..+90 d)."""
    m = {}
    for part, dt in BASE.items():
        f = glob.glob(str(RAW / f"dt_{dt}_내원_*.csv"))[0]
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig", usecols=["환자식별자", "내원식별자"])
        m[part] = d.drop_duplicates("내원식별자").set_index("내원식별자")["환자식별자"]
    return m


def time_stats(s, name):
    s = s.dropna()
    t = pd.to_datetime(s, errors="coerce")
    nm = ((t.dt.hour != 0) | (t.dt.minute != 0)).mean() if len(t) else float("nan")
    return f"{name}: filled={len(s):,} non-midnight={nm:.3f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    vis = base_visits()
    only = set(sys.argv[1:])  # optional: DT numbers to check, e.g. `1796 1799`; results are appended to the txt
    files = sorted(f for f in glob.glob(str(RAW / "dt_*.csv")) if Path(f).name.split("_")[1] in PART and (not only or Path(f).name.split("_")[1] in only))
    for f in files:
        f = Path(f)
        dt, tab = f.name.split("_")[1], "_".join(f.stem.split("_")[2:-1])
        n_name = int(f.stem.split("_")[-1])
        part = PART[dt]
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig", low_memory=False)
        say(f"\n=== dt_{dt} {tab} (part {part}): rows={len(d):,} name={n_name:,} match={len(d) == n_name}")
        say(f"columns: {list(d.columns)}")
        say(f"patients={d['환자식별자'].nunique():,}")
        if "내원식별자" in d.columns:
            v = d["내원식별자"]
            known = v.isin(vis[part].index)
            say(f"내원식별자 missing={v.isna().mean():.4f}; rows whose visit is in base bundle={known.mean():.4f}")
            link = d.loc[known, ["환자식별자", "내원식별자"]].drop_duplicates()
            link["base"] = link["내원식별자"].map(vis[part])
            g = link.groupby("환자식별자")["base"].nunique()
            say(f"patients linkable to base={len(g):,}; each maps to exactly one base patient={(g == 1).mean():.4f}; distinct base patients reached={link['base'].nunique():,}")
        for c in d.columns:
            if c.endswith("일시"):
                say("  " + time_stats(d[c], c) + f" of {len(d):,}")
        fill = (d.notna().mean()).round(3)
        say("fill rate by column: " + ", ".join(f"{c}={v}" for c, v in fill.items() if c not in ("번호",)))
        # tab-specific code/label frequencies (dictionary-level, not patient-level)
        if tab == "지속약물투여":
            for c in ("처방약물코드", "주입속도단위", "약물용량단위"):
                cc = [x for x in d.columns if c in x]
                if cc:
                    say(f"  top {cc[0]}: {d[cc[0]].value_counts().head(25).to_dict()}")
        if tab == "수혈":
            cc = [x for x in d.columns if "혈액제제" in x]
            if cc:
                say(f"  {cc[0]}: {d[cc[0]].value_counts().head(15).to_dict()}")
        if tab == "검체정보":
            for c in d.columns:
                if ("검체" in c and ("코드" in c or "명" in c or "종류" in c)) and d[c].nunique() < 400:
                    say(f"  top {c}: {d[c].value_counts().head(20).to_dict()}")
        if tab == "간호수행":
            for c in ("처방구분코드", "수행상태코드", "실제투여단위코드"):
                if c in d.columns:
                    say(f"  top {c}: {d[c].value_counts().head(15).to_dict()}")
            if "실제투여용량" in d.columns:
                x = pd.to_numeric(d["실제투여용량"], errors="coerce")
                say(f"  실제투여용량 numeric share={x.notna().mean():.3f}")
        if tab == "약품":
            for c in ("투여경로", "제형분류", "약효대분류"):
                cc = [x for x in d.columns if x == c]
                if cc:
                    say(f"  top {c}: {d[c].value_counts().head(15).to_dict()}")
            atc = [x for x in d.columns if "ATC" in x]
            if atc:
                a = d[atc[0]].fillna("")
                say(f"  ATC filled={(a != '').mean():.3f}; J01 rows={a.str.startswith('J01').sum():,}; B05 (IV solutions) rows={a.str.startswith('B05').sum():,}; C01CA rows={a.str.startswith('C01CA').sum():,}; C03 rows={a.str.startswith('C03').sum():,}; H02 rows={a.str.startswith('H02').sum():,}")
                say(f"  patients with J01={d.loc[a.str.startswith('J01'), '환자식별자'].nunique():,}; with B05={d.loc[a.str.startswith('B05'), '환자식별자'].nunique():,}; with C01CA={d.loc[a.str.startswith('C01CA'), '환자식별자'].nunique():,}")
        del d
    with open(OUT / "stage3_series_check.txt", "a" if only else "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
