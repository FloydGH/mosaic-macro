from __future__ import annotations
import os
import pandas as pd
from fredapi import Fred
from ..cache import get_series_cached
from ..cache import get_series_cached

def _fred(cfg: dict) -> Fred:
    key = os.environ.get(cfg['fred'].get('api_key_env','FRED_API_KEY'), None)
    if not key:
        raise RuntimeError("FRED API key not set. Export it as specified in config.fred.api_key_env.")
    return Fred(api_key=key)

def _try(fred: Fred, sid: str, start: str):
    try:
        s = get_series_cached(lambda _sid,_start: get_series_cached(lambda sid,start: get_series_cached(lambda sid,start: fred.get_series(sid, observation_start=start), sid, start), _sid, _start), sid, start)
        s.index = pd.to_datetime(s.index)
        return s.rename(sid).sort_index()
    except Exception:
        return None

def _first_ok(fred: Fred, candidates: list[str], start: str):
    last_err = None
    for sid in candidates:
        try:
            s = get_series_cached(lambda _sid,_start: get_series_cached(lambda sid,start: get_series_cached(lambda sid,start: fred.get_series(sid, observation_start=start), sid, start), _sid, _start), sid, start)
            s.index = pd.to_datetime(s.index)
            return s.rename(sid).sort_index(), sid
        except Exception as e:
            last_err = e
            continue
    return None, last_err

def load_fred_pillars(cfg: dict) -> dict[str, pd.DataFrame]:
    F = _fred(cfg)
    S = cfg['fred']['series']
    start = cfg['fred'].get('start', '2015-01-01')
    out: dict[str, pd.DataFrame] = {}
    walcl = _try(F, S.get('walcl','WALCL'), start)
    rrp   = _try(F, S.get('rrp','RRPONTSYD'), start)
    tga   = _try(F, S.get('tga','WTREGEN'), start)
    if walcl is not None and rrp is not None and tga is not None:
        liq_lvl = walcl.resample('M').last() - rrp.resample('M').last() - tga.resample('M').last()
        liq_val = liq_lvl.diff(3)
        out['liquidity'] = pd.DataFrame({'date': liq_val.index, 'value': liq_val.values}).dropna()
    else:
        print("[warn] Skipping LIQUIDITY pillar (missing WALCL/RRP/TGA)")
    no   = _try(F, S.get('ism_new_orders','NAPMNOI'), start)
    inv  = _try(F, S.get('ism_inventories','NAPMII'), start)
    used = None
    if no is not None and inv is not None:
        gr = (no - inv).resample('M').last(); used = "ISM NO-Inv"
        out['growth'] = pd.DataFrame({'date': gr.index, 'value': gr.values}).dropna()
    else:
        cfnai = _try(F, 'CFNAI', start)
        if cfnai is not None:
            used = "CFNAI"
            out['growth'] = pd.DataFrame({'date': cfnai.index, 'value': cfnai.values}).dropna()
        else:
            indpro = _try(F, 'INDPRO', start)
            if indpro is not None:
                used = "INDPRO YoY"
                ind_m = indpro.resample('M').last()
                yoy = ind_m.pct_change(12)*100.0
                out['growth'] = pd.DataFrame({'date': yoy.index, 'value': yoy.values}).dropna()
            else:
                print("[warn] Skipping GROWTH pillar (no ISM/CFNAI/INDPRO)")
    if used: print(f"[info] GROWTH pillar source: {used}")
    infl, used_infl = _first_ok(F, [S.get('breakevens_5y','T5YIE'), 'T10YIE'], start)
    if infl is not None:
        infl_m = infl.resample('M').last()
        out['inflation'] = pd.DataFrame({'date': infl_m.index, 'value': infl_m.values}).dropna()
        if used_infl != S.get('breakevens_5y','T5YIE'):
            print(f"[warn] Using fallback for INFLATION: {used_infl}")
    else:
        print("[warn] Skipping INFLATION pillar (no breakevens available)")
    hy = _try(F, S.get('hy_oas','BAMLH0A0HYM2'), start)
    if hy is None:
        baa = _try(F, 'BAA', start); gs10 = _try(F, 'GS10', start)
        if baa is not None and gs10 is not None:
            spread = (baa - gs10).resample('M').last()*100.0
            out['credit'] = pd.DataFrame({'date': spread.index, 'value': spread.values, 'hy_oas_bps': spread.values}).dropna()
            print("[warn] Using fallback for CREDIT: (BAA - GS10)*100")
        else:
            print("[warn] Skipping CREDIT pillar (no HY OAS and no BAA/GS10 fallback)")
    else:
        hy_bps = hy.resample('M').last()*100.0
        out['credit'] = pd.DataFrame({'date': hy_bps.index, 'value': hy_bps.values, 'hy_oas_bps': hy_bps.values}).dropna()
    gfdebtn = _try(F, S.get('gfdebtn','GFDEBTN'), start)
    gdp_nom = _try(F, S.get('gdp_nom','GDP'), start)
    gs10    = _try(F, S.get('gs10','GS10'), start)
    if (tga is not None) and (gfdebtn is not None) and (gdp_nom is not None) and (gs10 is not None):
        tga_m   = tga.resample('M').last()
        gs10_m  = (gs10/100.0).resample('M').last()
        gdp_lvl_q = gdp_nom/4.0
        gdp_lvl_m = gdp_lvl_q.resample('Q').last().resample('M').ffill()
        debt_q    = gfdebtn.resample('Q').last()
        debt_m    = debt_q.resample('M').ffill()
        debt_ratio = (debt_m / gdp_lvl_m).dropna()
        svc_press  = (debt_ratio * gs10_m).dropna()
        tga_impulse = (-tga_m.diff(3)).dropna()
        fiscal = (tga_impulse.reindex_like(svc_press)).to_frame(name='tga_impulse')
        fiscal['svc_press'] = svc_press.values
        fiscal['value'] = fiscal['tga_impulse'] - fiscal['svc_press']
        out['fiscal'] = fiscal[['value']].rename_axis('date').reset_index().dropna()
        print("[info] FISCAL pillar: using TGA drawdown minus debt-service pressure")
    else:
        print("[warn] Skipping FISCAL pillar (need TGA, GFDEBTN, GDP, GS10)")
    return out
