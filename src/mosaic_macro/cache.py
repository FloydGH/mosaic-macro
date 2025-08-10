from __future__ import annotations
import time, pandas as pd
from pathlib import Path

CACHE_DIR = Path("data/.cache"); CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _meta_path(sid:str)->Path: return CACHE_DIR/f"{sid}.meta"
def _data_path(sid:str)->Path: return CACHE_DIR/f"{sid}.csv"

def get_series_cached(fetch_fn, sid:str, start:str, ttl_days:int=3) -> pd.Series:
    mp, dp = _meta_path(sid), _data_path(sid)
    now = time.time()
    if mp.exists() and dp.exists():
        try:
            ts = float(mp.read_text().strip())
            if now - ts < ttl_days*86400:
                s = pd.read_csv(dp, index_col=0, parse_dates=True).iloc[:,0]
                s.index = pd.to_datetime(s.index)
                return s
        except Exception:
            pass
    s = fetch_fn(sid, start)
    df = s.to_frame("v"); df.index = pd.to_datetime(df.index)
    df.to_csv(dp)
    mp.write_text(str(now))
    return df["v"]
