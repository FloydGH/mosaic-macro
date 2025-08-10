from __future__ import annotations
import pandas as pd

def allocation_for_regime(regime: str, templates: dict) -> pd.Series:
    tmpl = templates.get(regime)
    if not tmpl:
        raise ValueError(f"No allocation template for regime {regime}")
    s = pd.Series(tmpl, dtype=float)
    return s / s.sum()
