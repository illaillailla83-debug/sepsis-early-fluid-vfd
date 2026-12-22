"""Stage 3, base bundle (DT1783/DT1784): integrity checks and cross-export linkage test.

Prints aggregates only; never prints patient rows. Output also saved to data_derived/stage3_base_check.txt.
Questions answered:
 1. Do row counts match the file names? What columns does each tab have?
 2. Is the patient id consistent across tabs of one export, and across exports (stage 2 vs stage 3)?
 3. Are 내원식별자 / 진단식별자 stable across exports, so they can link bundles?
 4. Do ICU admission date-times carry hour resolution? Is the index date recoverable?
"""
import glob
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data_raw", ROOT / "data_derived"
L = []


def say(s=""):
    L.append(str(s))


def load(dt, tab):
    f = glob.glob(str(RAW / f"dt_{dt}_{tab}_*.csv"))
    if not f:
        return None
    d = pd.read_csv(f[0], dtype=str, encoding="utf-8-sig")
    n = int(Path(f[0]).stem.split("_")[-1])
    say(f"dt_{dt} {tab}: rows={len(d):,} name={n:,} match={len(d) == n} patients={d['환자식별자'].nunique():,}")
    return d


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tabs = ["환자", "사망", "내원", "전과전동", "중환자실 내원기록", "진단", "수술_시술", "과거력", "응급환자정보"]
    D = {}
    for tab in tabs:
        parts = [load(dt, tab) for dt in ("1783", "1784")]
        parts = [p for p in parts if p is not None]
        if parts:
            D[tab] = pd.concat(parts, ignore_index=True)
            say(f"  columns: {list(parts[0].columns)}")
    say()
    pat = set(D["환자"]["환자식별자"])
    for tab, d in D.items():
        ids = set(d["환자식별자"])
        say(f"[{tab}] patients={len(ids):,} in patient tab={len(ids & pat):,} coverage of 8,908={len(ids & pat) / len(pat):.3f}")

    # --- linkage with stage 2 exports (different DT, same patients)
    s2 = pd.concat([pd.read_csv(f, dtype=str, encoding="utf-8-sig", usecols=["환자식별자", "진단식별자", "내원식별자", "기준시점"])
                    for f in sorted(glob.glob(str(RAW / "dt_177[2-6]_진단_*.csv")))], ignore_index=True)
    dx = D["진단"]
    say()
    say(f"stage2 dx rows={len(s2):,}; stage3 dx rows={len(dx):,}")
    say(f"patient ids shared stage2 vs stage3: {len(set(s2['환자식별자']) & pat):,}")
    for key in ("진단식별자", "내원식별자"):
        a, b = set(s2[key].dropna()), set(dx[key].dropna())
        say(f"{key}: stage2 unique={len(a):,} stage3 unique={len(b):,} shared={len(a & b):,}")
    m = s2.drop_duplicates("진단식별자").merge(dx.drop_duplicates("진단식별자")[["진단식별자", "환자식별자", "기준시점"]], on="진단식별자", suffixes=("_s2", "_s3"))
    say(f"dx rows linked by 진단식별자: {len(m):,}")
    if len(m):
        one = m.groupby("환자식별자_s3")["환자식별자_s2"].nunique()
        rev = m.groupby("환자식별자_s2")["환자식별자_s3"].nunique()
        say(f"  stage3 patients linked={len(one):,}; mapping 1:1? s3->s2 max={one.max()} s2->s3 max={rev.max()}")
        say(f"  index date agrees on linked rows: {(pd.to_datetime(m['기준시점_s2']) == pd.to_datetime(m['기준시점_s3'])).mean():.4f}")
    v = D["내원"]
    say(f"내원식별자 in 내원 tab unique={v['내원식별자'].nunique():,}; maps to one patient each: {(v.groupby('내원식별자')['환자식별자'].nunique() == 1).mean():.4f}")

    # --- ICU tab: time resolution and index date
    icu = D["중환자실 내원기록"]
    for c in icu.columns:
        if "일시" in c:
            s = icu[c].dropna()
            say(f"ICU {c}: filled={len(s) / len(icu):.3f} format={s.str.replace(r'[0-9]', '9', regex=True).value_counts().head(3).to_dict()}")
            t = pd.to_datetime(s, errors="coerce")
            say(f"   non-midnight share={((t.dt.hour != 0) | (t.dt.minute != 0)).mean():.3f}")
    if "기준시점" in icu.columns:
        dcol = [c for c in icu.columns if c == "시작일자"]
        if dcol:
            first = icu.assign(d=pd.to_datetime(icu[dcol[0]], errors="coerce"), i=pd.to_datetime(icu["기준시점"], errors="coerce"))
            hit = first.assign(eq=first.d == first.i).groupby("환자식별자")["eq"].any()
            say(f"ICU patients={icu['환자식별자'].nunique():,}; with an ICU start on the index date={hit.mean():.4f}")
            say(f"index year distribution: {first.drop_duplicates('환자식별자').i.dt.year.value_counts().sort_index().to_dict()}")
    for tab in ("내원", "사망", "응급환자정보", "수술_시술", "전과전동"):
        d = D[tab]
        for c in d.columns:
            if "일시" in c:
                s = d[c].dropna()
                t = pd.to_datetime(s, errors="coerce")
                say(f"{tab} {c}: filled={len(s) / len(d):.3f} non-midnight={((t.dt.hour != 0) | (t.dt.minute != 0)).mean():.3f}")
    for c in ("의료기관",):
        say(f"ICU {c}: {icu[c].value_counts().to_dict()}")
    for c in D["내원"].columns:
        if c in ("내원유형", "내원유형상세"):
            say(f"내원 {c}: {D['내원'][c].value_counts().head(8).to_dict()}")
    dth = D["사망"]
    say(f"death tab patients={dth['환자식별자'].nunique():,} ({dth['환자식별자'].nunique() / len(pat):.3f} of cohort)")
    (OUT / "stage3_base_check.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
