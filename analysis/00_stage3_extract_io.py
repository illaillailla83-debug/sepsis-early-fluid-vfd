import pandas as pd, sys, glob
sys.stdout.reconfigure(encoding='utf-8')
SRC={1:("1794","1783"),2:("1798","1784")}
parts=[]
for part,(dt,base) in SRC.items():
    v=pd.read_csv(glob.glob(f'data_raw/dt_{base}_내원_*.csv')[0],dtype=str,encoding='utf-8-sig',usecols=['환자식별자','내원식별자'])
    vmap=v.drop_duplicates('내원식별자').set_index('내원식별자')['환자식별자']
    for ch in pd.read_csv(glob.glob(f'data_raw/dt_{dt}_임상관찰_*.csv')[0],dtype=str,encoding='utf-8-sig',usecols=['내원식별자','측정일시','항목명','임상관찰분류','측정값(숫자)','측정장소'],chunksize=2_000_000):
        ch=ch[ch['임상관찰분류'].isin(['섭취량','배설량'])|ch['항목명'].isin(['투약오더(I/O)','투약오더'])].copy()
        ch['pid']=ch['내원식별자'].map(vmap); parts.append(ch.dropna(subset=['pid']).drop(columns=['내원식별자']))
d=pd.concat(parts,ignore_index=True); d['t']=pd.to_datetime(d['측정일시'],errors='coerce'); d['v']=pd.to_numeric(d['측정값(숫자)'],errors='coerce')
d.drop(columns=['측정일시','측정값(숫자)']).to_pickle('data_derived/obs_io_all.pkl'); print('saved',len(d))
