"""Stage 2: from the diagnosis exports (ICU patients, diagnoses within +-30 days of first ICU admission),
keep patients with a pneumonia or intra-abdominal infection code and write the stage-3 upload lists.

Input : ../data_raw/dt_1772..1776_진단_*.csv          (HRS export, one row per diagnosis entry)
        ../data_derived/stage2_upload_parts/a8k_part*.xlsx (what was uploaded; row order = HRS id order)
Output: ../data_derived/stage2_summary.txt               (aggregate counts only)
        ../data_derived/stage3_upload_parts/s3_part*.xlsx  (환자번호, 기준시점; <= 7,800 rows each)
Prints aggregates only; never prints patient rows.

This is a SCREEN, deliberately broad. Sepsis-3 and the final source classification are applied later
in 00_stage4_sofa_sepsis3.py and 00_stage5_source_exclusions.py. Code lists follow the analysis plan.
Column names are detected, not assumed.
"""
import glob
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
PARTS_IN, PARTS_OUT = OUT / "stage2_upload_parts", OUT / "stage3_upload_parts"
CHUNK = 7800

PULM = r"^(J1[0-8]|J690|J85|J86)"          # influenza/pneumonia, aspiration pneumonitis, lung abscess, empyema
ABDO = r"^(K35|K57|K630|K631|K65|K2[5-8]|K550|K80|K81|K830|K85|K750)"  # SAP list; J10-J11 added to PULM as a screen only
SEPSIS = r"^(A40|A41|R651|R572)"
COVID = r"^(U071|U072)"


def pick(cols, *cands):
    for c in cands:
        for col in cols:
            if c in col:
                return col
    raise KeyError(f"none of {cands} in {list(cols)}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(f for f in glob.glob(str(RAW / "dt_*.csv")) if re.search(r"dt_177[2-6]_", Path(f).name))
    lines = [f"diagnosis files found: {len(files)} (expected 5)"]
    frames = []
    for f in files:
        f = Path(f)
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
        n_name = int(f.stem.split("_")[-1])
        lines.append(f"{f.name}: rows={len(d):,} file-name={n_name:,} match={len(d) == n_name}")
        d["__dt"] = f.name.split("_")[1]
        frames.append(d)
    if not frames:
        print("\n".join(lines)); return
    df = pd.concat(frames, ignore_index=True)
    lines.append(f"columns: {list(frames[0].columns)}")
    pid = pick(df.columns, "환자식별자", "환자번호")
    kcd = pick(df.columns, "KCD9 진단코드", "KCD")
    idx = pick(df.columns, "기준시점")
    code = df[kcd].fillna("").str.replace(".", "", regex=False).str.upper().str.strip()
    for name, pat in (("pulm", PULM), ("abdo", ABDO), ("sepsis", SEPSIS), ("covid", COVID)):
        df[name] = code.str.match(pat)
    lines.append(f"rows total: {len(df):,}; unique patients: {df[pid].nunique():,}; id length: {df[pid].str.len().value_counts().to_dict()}")
    lines.append(f"KCD code missing: {(code == '').sum():,}")
    per = df.groupby(pid).agg(pulm=("pulm", "any"), abdo=("abdo", "any"), sepsis=("sepsis", "any"), covid=("covid", "any"), idx=(idx, "first"), n_idx=(idx, "nunique"))
    lines.append(f"patients with >1 index date in export (should be 0): {(per.n_idx > 1).sum():,}")
    lines.append("\n[patients by screen flags]\n" + per.groupby(["pulm", "abdo"]).size().to_string())
    lines.append("\n[sepsis code among screened]\n" + pd.crosstab(per.pulm | per.abdo, per.sepsis).to_string())
    lines.append(f"covid code: {per.covid.sum():,}")
    keep = per[per.pulm | per.abdo]
    lines.append(f"\nkept for stage 3 (pulm or abdo code): {len(keep):,}")
    lines.append("top 30 matching codes (code: rows)\n" + code[df.pulm | df.abdo].str[:3].value_counts().head(30).to_string())

    # Are the exported ids the same 40-char ids as stage 1? If yes the upload list is direct.
    up = pd.concat([pd.read_excel(p, dtype=str) for p in sorted(PARTS_IN.glob("a8k_part*.xlsx"))], ignore_index=True)
    up.columns = ["환자번호", "기준시점"]
    same = keep.index.isin(up["환자번호"]).mean() if len(keep) else float("nan")
    lines.append(f"\nshare of kept export ids found among uploaded stage-1 ids: {same:.4f}")
    if same == 1.0:
        out = up[up["환자번호"].isin(keep.index)]
        chk = out.merge(keep[["idx"]], left_on="환자번호", right_index=True)
        lines.append(f"index-date agreement upload vs export: {(pd.to_datetime(chk['기준시점']) == pd.to_datetime(chk['idx'])).mean():.4f}")
        PARTS_OUT.mkdir(exist_ok=True)
        n = math.ceil(len(out) / CHUNK)
        for i in range(n):
            part = out.iloc[i * CHUNK:(i + 1) * CHUNK]
            part.to_excel(PARTS_OUT / f"s3_part{i + 1}of{n}_{len(part)}.xlsx", index=False)
        lines.append(f"wrote {n} stage-3 upload file(s), {len(out):,} patients")
    else:
        # HRS re-encrypts ids on every export, but accepts exported 40-char ids on upload (as it did for stage 1 -> 2).
        # So the stage-3 list uses the stage-2 exported ids with the index date carried in the export.
        out = keep.reset_index()[[pid, "idx"]]
        out.columns = ["환자번호", "기준시점"]
        fmt_up = up["기준시점"].str.replace(r"\d", "9", regex=True).value_counts().to_dict()
        fmt_ex = out["기준시점"].str.replace(r"\d", "9", regex=True).value_counts().to_dict()
        lines.append(f"ids differ from stage 1 (re-encrypted per export). index-date format uploaded={fmt_up} exported={fmt_ex}")
        out["기준시점"] = pd.to_datetime(out["기준시점"]).dt.strftime("%Y-%m-%d")
        lines.append(f"index dates within uploaded range: {out['기준시점'].between(pd.to_datetime(up['기준시점']).min().strftime('%Y-%m-%d'), pd.to_datetime(up['기준시점']).max().strftime('%Y-%m-%d')).mean():.4f}")
        PARTS_OUT.mkdir(exist_ok=True)
        for old in PARTS_OUT.glob("s3_part*.xlsx"):
            old.unlink()
        n = math.ceil(len(out) / CHUNK)
        size = math.ceil(len(out) / n)
        for i in range(n):
            part = out.iloc[i * size:(i + 1) * size]
            part.to_excel(PARTS_OUT / f"s3_part{i + 1}of{n}_{len(part)}.xlsx", index=False)
        lines.append(f"wrote {n} stage-3 upload file(s) from exported ids, {len(out):,} patients")
    (OUT / "stage2_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
