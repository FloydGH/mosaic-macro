from __future__ import annotations
import pandas as pd
import numpy as np

def generate_sample_data(start='2022-01-01', periods=42, freq='M', seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.period_range(start=start, periods=periods, freq=freq).to_timestamp()

    def trend(noise=0.5, slope=0.05, base=0.0):
        x = np.arange(periods)
        return base + slope * x + noise * rng.standard_normal(periods)

    df = pd.DataFrame(index=idx)
    df['liquidity_idx'] = trend(0.8, 0.06, 0.0)
    df['fiscal_idx'] = trend(0.5, 0.03, -0.5)
    df['growth_idx'] = trend(0.9, 0.02, 0.0)
    df['inflation_idx'] = trend(0.7, 0.00, 0.2)
    df['credit_stress'] = trend(0.9, -0.02, 0.3) * -1 + rng.standard_normal(periods)*0.2
    df['secular_idx'] = trend(0.4, 0.08, 0.0)
    df['hy_oas_bps'] = 350 + 30*rng.standard_normal(periods) + (df['credit_stress']>1.0).astype(int)*150
    return df.reset_index(names='date')
