from __future__ import annotations
import pandas as pd
import numpy as np

def load_from_sample(sample_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        'liquidity': sample_df[['date','liquidity_idx']].rename(columns={'liquidity_idx':'value'}),
        'fiscal':    sample_df[['date','fiscal_idx']].rename(columns={'fiscal_idx':'value'}),
        'growth':    sample_df[['date','growth_idx']].rename(columns={'growth_idx':'value'}),
        'inflation': sample_df[['date','inflation_idx']].rename(columns={'inflation_idx':'value'}),
        'credit':    sample_df[['date','credit_stress','hy_oas_bps']].rename(columns={'credit_stress':'value'}),
        'secular':   sample_df[['date','secular_idx']].rename(columns={'secular_idx':'value'}),
    }

def zscore(series: pd.Series, win: int = 24, clip: float = 2.0) -> pd.Series:
    s = series.copy()
    roll_mean = s.rolling(win, min_periods=max(6, win//3)).mean()
    roll_std = s.rolling(win, min_periods=max(6, win//3)).std(ddof=0)
    z = (s - roll_mean) / roll_std
    z = z.clip(lower=-clip, upper=clip)
    return z
