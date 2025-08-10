from __future__ import annotations
import os, json
import typer
from rich import print as rprint
from rich.table import Table
from pathlib import Path
import pandas as pd
import requests

from .config import load_config
from .sample_data import generate_sample_data
from . import pillars as P
from .engine import compute_pillar_scores, compute_regimes
from .allocation import allocation_for_regime
from .equity_screen import toy_factor_table, score_equities, pick_by_regime
from .data_sources.fred_loader import load_fred_pillars

app = typer.Typer(add_completion=False, help="Mosaic Macro CLI")

def _compute(cfg: dict, source: str = "sample") -> pd.DataFrame:
    if source == "sample":
        sdf = generate_sample_data()
        loaders = P.load_from_sample(sdf)
    elif source == "fred":
        loaders = load_fred_pillars(cfg)
    else:
        raise typer.BadParameter("Unknown --source. Use 'sample' or 'fred'.")
    scored = compute_pillar_scores(loaders, cfg['weights'])
    out = compute_regimes(scored, cfg['regimes'])
    return out

def _last_valid_row(df: pd.DataFrame, min_pillars:int=0) -> pd.Series:
    if df.empty:
        raise typer.Exit(code=1)
    zcols = [c for c in df.columns if c.endswith('_z')]
    if min_pillars>0 and zcols:
        valid = df.loc[df[zcols].notna().sum(axis=1) >= min_pillars]
        if not valid.empty:
            return valid.iloc[-1]
    if 'mosaic_score' in df.columns:
        v2 = df[df['mosaic_score'].notna()]
        if not v2.empty:
            return v2.iloc[-1]
    if zcols:
        v3 = df.dropna(subset=zcols, how='any')
        if not v3.empty:
            return v3.iloc[-1]
    return df.iloc[-1]

def _print_last_row(df: pd.DataFrame, min_pillars:int=0):
    last = _last_valid_row(df, min_pillars=min_pillars)
    d = last.get('date')
    title = f"Mosaic Score & Regime — {getattr(d,'date',lambda: d)()}" if d is not None else "Mosaic Score & Regime"
    t = Table(title=title)
    for col in [c for c in df.columns if c.endswith('_z')] + ['mosaic_score','regime','hy_oas_bps']:
        if col in last.index:
            val = last[col]
            t.add_row(col, f"{val:.3f}" if isinstance(val, (float,int)) else (str(val) if val is not None else ""))
    rprint(t)
    return last

def _send_slack(msg: str):
    url = os.environ.get("MOSAIC_SLACK_WEBHOOK")
    if not url:
        return
    try:
        requests.post(url, data=json.dumps({"text": msg}), headers={"Content-Type": "application/json"}, timeout=5)
    except Exception:
        pass

def _check_alerts(df: pd.DataFrame, cfg: dict, min_pillars:int=0):
    if len(df) < 2:
        return
    last = _last_valid_row(df, min_pillars=min_pillars)
    prev = df[df['mosaic_score'].notna()].iloc[-2] if len(df[df['mosaic_score'].notna()])>=2 else df.iloc[-2]
    alerts = []
    if 'regime' in last and 'regime' in prev and str(last['regime']) != str(prev['regime']):
        alerts.append(f"🛎️ Regime flip: {prev['regime']} → {last['regime']} on {str(last['date'])[:10]}")
    hy = last.get('hy_oas_bps')
    try:
        hy = float(hy)
    except Exception:
        hy = None
    hy_th = cfg['regimes']['risk_trigger'].get('hy_oas_bps', 600)
    if hy is not None and hy >= hy_th:
        alerts.append(f"⚠️ HY OAS {hy:.0f} bps ≥ threshold {hy_th} bps")
    for a in alerts:
        rprint(f"[bold red]{a}[/bold red]")
        _send_slack(a)

@app.command()
def run(source: str = typer.Option("sample", "--source", help="sample or fred"),
        cfg: str = typer.Option(None, "--config"),
        outdir: str = typer.Option("outputs", "--outdir"),
        alert: bool = typer.Option(False, "--alert"),
        min_pillars: int = typer.Option(0, "--min-pillars")):
    C = load_config(cfg)
    df = _compute(C, source=source)
    last = _print_last_row(df, min_pillars=min_pillars)
    if alert:
        _check_alerts(df, C, min_pillars=min_pillars)
    alloc = allocation_for_regime(last['regime'], C['allocation'])
    uni = C['equity_universe']
    scored = score_equities(toy_factor_table(uni), C['equity_factors'])
    picks = pick_by_regime(scored, last['regime'])
    Path(outdir).mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{outdir}/mosaic_history.csv", index=False)
    alloc.to_csv(f"{outdir}/allocation_{last['date'].date()}.csv")
    picks.to_csv(f"{outdir}/equity_picks_{last['date'].date()}.csv", index=False)
    rprint(f"[bold green]Saved outputs to {outdir}[/bold green]")

@app.command()
def compute(source: str = typer.Option("sample", "--source"),
            cfg: str = typer.Option(None, "--config"),
            min_pillars: int = typer.Option(0, "--min-pillars")):
    C = load_config(cfg)
    df = _compute(C, source=source)
    _print_last_row(df, min_pillars=min_pillars)

@app.command()
def alloc(source: str = typer.Option("sample", "--source"),
          cfg: str = typer.Option(None, "--config"),
          min_pillars: int = typer.Option(0, "--min-pillars")):
    C = load_config(cfg)
    df = _compute(C, source=source)
    last = _last_valid_row(df, min_pillars=min_pillars)
    a = allocation_for_regime(last['regime'], C['allocation'])
    rprint(f"[bold cyan]{last['regime']} allocation ({last['date'].date()})[/bold cyan]")
    for k, v in a.items():
        rprint(f"{k:16s} : {v:5.1%}")

@app.command()
def screen(source: str = typer.Option("sample", "--source"),
           cfg: str = typer.Option(None, "--config"),
           top: int = typer.Option(3, "--top"),
           min_pillars: int = typer.Option(0, "--min-pillars")):
    C = load_config(cfg)
    df = _compute(C, source=source)
    last = _last_valid_row(df, min_pillars=min_pillars)
    scored = score_equities(toy_factor_table(C['equity_universe']), C['equity_factors'])
    picks = pick_by_regime(scored, last['regime'], top_n_per_bucket=top)
    rprint(f"[bold magenta]Equity picks for {last['regime']}[/bold magenta]")
    rprint(picks[['bucket','ticker','score']])

if __name__ == "__main__":
    app()
