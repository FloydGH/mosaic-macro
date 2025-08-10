from __future__ import annotations
import pandas as pd
import numpy as np

def toy_factor_table(universe: dict[str, list[str]], seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for bucket, tickers in universe.items():
        for t in tickers:
            rows.append({
                'ticker': t,
                'bucket': bucket,
                'quality': rng.uniform(0.4, 0.95),
                'revisions': rng.uniform(0.3, 0.9),
                'margin_stability': rng.uniform(0.3, 0.95),
                'capex_to_sales_uptrend': rng.uniform(0.2, 0.95),
            })
    return pd.DataFrame(rows)

def score_equities(df: pd.DataFrame, factor_weights: dict[str,float]) -> pd.DataFrame:
    w = factor_weights
    score = (
        df['quality'] * w.get('quality', 0.25) +
        df['revisions'] * w.get('revisions', 0.25) +
        df['margin_stability'] * w.get('margin_stability', 0.25) +
        df['capex_to_sales_uptrend'] * w.get('capex_to_sales_uptrend', 0.25)
    )
    out = df.copy()
    out['score'] = score
    return out.sort_values(['bucket','score'], ascending=[True, False]).reset_index(drop=True)

def pick_by_regime(scored: pd.DataFrame, regime: str, top_n_per_bucket: int = 3) -> pd.DataFrame:
    pref = {
        "Melt-Up": {"ai_compute": top_n_per_bucket, "ai_software": top_n_per_bucket, "power_grid": top_n_per_bucket, "dc_reits": 2, "gold_miners": 1, "energy": 2},
        "Goldilocks": {"ai_compute": top_n_per_bucket, "ai_software": top_n_per_bucket, "power_grid": 2, "dc_reits": 2, "gold_miners": 1, "energy": 1},
        "Stagflation Pinch": {"energy": top_n_per_bucket, "gold_miners": top_n_per_bucket, "power_grid": 2, "ai_compute": 2, "ai_software": 2, "dc_reits": 1},
        "Risk-Off": {"power_grid": 2, "dc_reits": 2, "gold_miners": 2, "ai_compute": 1, "ai_software": 1, "energy": 1},
    }.get(regime, {})
    picks = []
    for bucket, k in pref.items():
        sub = scored[scored['bucket']==bucket].head(k)
        picks.append(sub)
    return pd.concat(picks).reset_index(drop=True) if picks else scored.head(10)
