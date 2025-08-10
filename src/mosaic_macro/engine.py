from __future__ import annotations
import pandas as pd
import numpy as np
from .pillars import zscore

REGIME_MELT_UP = "Melt-Up"
REGIME_GOLDILOCKS = "Goldilocks"
REGIME_STAG_PINCH = "Stagflation Pinch"
REGIME_RISK_OFF = "Risk-Off"

def compute_pillar_scores(loaders: dict[str, pd.DataFrame], weights: dict[str,float], win:int=24) -> pd.DataFrame:
    dfs = []
    for name, df in (loaders or {}).items():
        if df is None or df.empty:
            continue
        df = df.sort_values('date')
        z = zscore(df['value'], win=win)
        part = pd.DataFrame({'date': df['date'], f'{name}_z': z})
        if name == 'credit' and 'hy_oas_bps' in df.columns:
            part['hy_oas_bps'] = df['hy_oas_bps'].values
        dfs.append(part)

    if not dfs:
        return pd.DataFrame(columns=['date','mosaic_score'])

    out = dfs[0].copy()
    for d in dfs[1:]:
        out = out.merge(d, on='date', how='outer')
    out = out.sort_values('date').reset_index(drop=True)

    present = {k: w for k, w in weights.items() if f"{k}_z" in out.columns}
    if not present:
        out['mosaic_score'] = pd.NA
        return out

    cols = list(present.keys())
    Z = out[[f"{k}_z" for k in cols]]
    W = pd.Series({f"{k}_z": w for k, w in present.items()}, dtype=float)

    Zw = Z.mul(W, axis=1)
    avail_w = (~Z.isna()).mul(W, axis=1).sum(axis=1)
    numer = Zw.fillna(0).sum(axis=1)
    denom = avail_w.replace(0, pd.NA)
    out['mosaic_score'] = numer / denom
    return out

def _to_num(x, default=np.nan):
    try:
        return float(pd.to_numeric(x, errors='coerce'))
    except Exception:
        return default

def classify_regime(row: pd.Series, thresholds: dict) -> str:
    hy_oas_thresh = thresholds['risk_trigger'].get('hy_oas_bps', 600.0)
    credit_z_trig = thresholds['risk_trigger'].get('credit_z', 1.0)

    credit_val = _to_num(row.get('credit_z', np.nan))
    hy_val     = _to_num(row.get('hy_oas_bps', np.nan))
    ms         = _to_num(row.get('mosaic_score', 0.0), 0.0)
    infl_z     = _to_num(row.get('inflation_z', 0.0), 0.0)

    risk_trigger = (np.isfinite(credit_val) and credit_val >= credit_z_trig) or \
                   (np.isfinite(hy_val) and hy_val >= hy_oas_thresh)
    if risk_trigger:
        return REGIME_RISK_OFF

    if ms >= thresholds.get('melt_up_min', 1.0):
        return REGIME_MELT_UP
    if ms >= thresholds.get('goldilocks_min', -0.5):
        if (ms >= 0) and (np.isfinite(infl_z) and infl_z > 0.5):
            return REGIME_STAG_PINCH
        return REGIME_GOLDILOCKS
    return REGIME_RISK_OFF

def compute_regimes(scored: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    if scored is None or scored.empty:
        return pd.DataFrame(columns=['date','mosaic_score','regime'])
    df = scored.copy()
    df['regime'] = [classify_regime(r, thresholds) for _, r in df.iterrows()]
    return df
