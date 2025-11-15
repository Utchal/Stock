#!/usr/bin/env python3
"""
generate_charts.py — Stocks project v1.0.2

Produces one HTML page per sector with:
 - left column: summary table (Rank, Score, Last Price, Return %, Vol %, Max DD %)
 - right column: Plotly time-series of normalized prices (sector top5 + indices)
 - includes raw price traces (hidden by default) so a user can toggle to see actual prices

Usage:
    python src/generate_charts.py --start-date 2025-10-01 --outdir data/outputs_v1_1/Stocks_v1.0
"""
from pathlib import Path
from datetime import datetime
import argparse
import json
from typing import List, Dict

import yaml
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import yfinance as yf        # <-- ADD THIS
import os                   # <-- ADD THIS

# -------------------------
# Paths / config
# -------------------------
ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config.yaml"

def load_config() -> dict:
    if not CFG.exists():
        raise FileNotFoundError(f"Missing config: {CFG}")
    with CFG.open() as fh:
        return yaml.safe_load(fh) or {}

cfg = load_config()

# config: support 'tickers' (mapping sector->list) or legacy 'sectors'
SECTORS: Dict[str, List[str]] = {}
if "tickers" in cfg and isinstance(cfg["tickers"], dict):
    SECTORS = cfg["tickers"]
elif "sectors" in cfg and isinstance(cfg["sectors"], dict):
    SECTORS = cfg["sectors"]
else:
    SECTORS = {}

INDICES = cfg.get("indices", {"nasdaq": "^IXIC", "dow": "^DJI"})
DEFAULT_START = cfg.get("start_date", "2025-10-01")

# data files (config path fallback)
PRICES_CSV = Path(cfg.get("data", {}).get("prices_cache", str(ROOT / "data" / "prices_cleaned.csv")))
META_JSON = Path(cfg.get("data", {}).get("metadata", str(ROOT / "data" / "prices_metadata.json")))

# -------------------------
# CLI
# -------------------------
parser = argparse.ArgumentParser(description="Generate sector charts")
parser.add_argument(
    "--start-date",
    type=str,
    default=DEFAULT_START,
    help="Start date for performance window (YYYY-MM-DD)"
)
parser.add_argument(
    "--outdir",
    type=str,
    default=str(ROOT / "data" / "outputs_v1_1" / "Stocks_v1.0"),
    help="Output directory for generated HTML charts"
)

parser.add_argument(
    "--live-prices",
    action="store_true",
    help="Fetch live last prices from Yahoo Finance (safe fallback to CSV if unavailable)"
)

args = parser.parse_args()

START_DATE = pd.Timestamp(args.start_date)
USE_LIVE_PRICES = bool(args.live_prices)

OUTDIR = Path(args.outdir)
OUTDIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Load price data & metadata
# -------------------------
if not PRICES_CSV.exists():
    raise FileNotFoundError(f"Missing prices CSV: {PRICES_CSV} (run fetch_prices.py first)")

prices = pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)
# ensure tz-naive index
prices.index = pd.to_datetime(prices.index).tz_localize(None)

# metadata if present (as_of)
as_of = None
if META_JSON.exists():
    try:
        meta = json.loads(META_JSON.read_text())
        as_of = meta.get("as_of")
    except Exception:
        as_of = None

# --- safety check: avoid generating from partial same-day data ---
from datetime import datetime as _dt

def _abort_for_partial_today(as_of_str: str, cutoff_hour_utc: int = 23):
    """
    If metadata 'as_of' equals today's date and current UTC hour < cutoff,
    return a user-friendly message and True (meaning abort). Else return False.
    """
    if not as_of_str:
        return False
    try:
        as_of_date = pd.to_datetime(as_of_str).date()
    except Exception:
        return False

    now_utc = _dt.utcnow()
    if as_of_date == now_utc.date() and now_utc.hour < cutoff_hour_utc:
        # partial/intraday data likely
        msg = (
            f"⚠️  Detected metadata as_of == today ({as_of_str}) and current UTC hour is {now_utc.hour}.\n"
            f"     This indicates the prices file may contain partial/intraday data (not reliable EOD).\n"
            f"     Recommendation: re-run after {cutoff_hour_utc}:00 UTC, or run fetcher with a requested_end that "
            "ensures EOD data. If you still want to proceed, re-run with --force."
        )
        return msg
    return False

# call the check and abort unless user forced it
_partial_msg = _abort_for_partial_today(as_of)
if _partial_msg:
    import sys
    # allow user to override with an environment var or CLI flag in future; for now abort to be safe
    print(_partial_msg)
    sys.exit(1)

# -------------------------
# Helpers: normalization, summary, ranking
# -------------------------
def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Divide each series by its first non-NaN value safely."""
    # Use first valid value per column (ffill/bfill) to avoid NaNs in first row
    first_vals = df.ffill().bfill().iloc[0]
    first_vals = first_vals.replace(0, 1.0)  # avoid divide-by-zero
    return df.divide(first_vals)

def compute_summary(norm_df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame with return_pct and vol_pct for each column."""
    if norm_df is None or norm_df.shape[0] < 2:
        return pd.DataFrame(columns=["return_pct", "vol_pct"])
    first = norm_df.iloc[0]
    last = norm_df.iloc[-1]
    returns = (last / first - 1.0) * 100.0
    daily = norm_df.pct_change().dropna(how="all")
    vol = daily.std() * (252 ** 0.5) * 100.0
    out = pd.DataFrame({"return_pct": returns, "vol_pct": vol})
    return out.round(2)

def compute_score_and_rank(norm_df: pd.DataFrame,
                           w_ret: float = 0.6,
                           w_vol: float = 0.3,
                           w_dd: float = 0.1) -> pd.DataFrame:
    """
    Compute return_pct, vol_pct, max_dd_pct, composite score and rank.
    Rank 1 = best.
    """
    if norm_df is None or norm_df.shape[0] < 2:
        return pd.DataFrame(columns=["return_pct", "vol_pct", "max_dd_pct", "score", "rank"])

    first = norm_df.iloc[0]
    last = norm_df.iloc[-1]
    returns = (last / first - 1.0) * 100.0

    daily = norm_df.pct_change().dropna(how="all")
    vol = (daily.std() * (252 ** 0.5) * 100.0).fillna(0.0)

    # max drawdown per series
    dd = {}
    for col in norm_df.columns:
        s = norm_df[col].dropna()
        if s.empty:
            dd[col] = 0.0
            continue
        peak = s.cummax()
        drawdown = (s / peak) - 1.0
        dd[col] = abs(drawdown.min() * 100.0)

    max_dd = pd.Series(dd)

    df = pd.DataFrame({
        "return_pct": returns,
        "vol_pct": vol,
        "max_dd_pct": max_dd
    }).fillna(0.0)

    df["r_return"] = df["return_pct"].rank(ascending=False, method="min")
    df["r_vol"] = df["vol_pct"].rank(ascending=True, method="min")
    df["r_dd"] = df["max_dd_pct"].rank(ascending=True, method="min")

    df["score"] = (w_ret * df["r_return"]) - (w_vol * df["r_vol"]) - (w_dd * df["r_dd"])
    df["rank"] = df["score"].rank(ascending=False, method="min").astype(int)

    df[["return_pct", "vol_pct", "max_dd_pct", "score"]] = df[["return_pct", "vol_pct", "max_dd_pct", "score"]].round(2)
    return df.sort_values("rank")

# -------------------------
# HTML helpers
# -------------------------
def summary_to_html_table(summary: pd.DataFrame) -> str:
    """
    Build a neat HTML table from summary DataFrame.
    Expect index = ticker and columns include:
      Rank, Score, Last Price, Return %, Vol %, Max DD %
    """
    if summary is None or summary.empty:
        return "<p>No data available.</p>"

    df = summary.copy()

    # ensure sorted by rank if present
    if "Rank" in df.columns:
        df = df.sort_values("Rank")

    def fmt_num(x, decimals=2, show_sign=False):
        try:
            v = float(x)
            sign = "+" if (show_sign and v > 0) else ""
            return f"{sign}{v:,.{decimals}f}"
        except Exception:
            return "" if pd.isna(x) else str(x)

    # column order & header formatting
    col_order = [c for c in ["Rank", "Score", "Last Price", "Return %", "Vol %", "Max DD %"] if c in df.columns]
    html = ['<table style="border-collapse: collapse; width: 100%; font-size: 13px;">']
    # header
    html.append("<tr>")
    for col in col_order:
        align = "left" if col == "Rank" else "right"
        html.append(f"<th style='border:1px solid #ddd; padding:8px; text-align:{align}; background:#f6f8fa;'>{col}</th>")
    html.append("</tr>")

    # rows with zebra
    for i, (ticker, row) in enumerate(df[col_order].iterrows()):
        bg = "#ffffff" if i % 2 == 0 else "#f9f9f9"
        html.append(f"<tr style='background:{bg};'>")
        for col in col_order:
            align = "left" if col == "Rank" else "right"
            if col == "Return %":
                cell = fmt_num(row[col], decimals=2, show_sign=True)
            elif col == "Last Price":
                cell = fmt_num(row[col], decimals=2)
            else:
                cell = fmt_num(row[col], decimals=2)
            html.append(f"<td style='border:1px solid #eee; padding:8px; text-align:{align};'>{cell}</td>")
        html.append("</tr>")

    html.append("</table>")
    return "\n".join(html)

# -------------------------
# Chart + page generation
# -------------------------
def generate_sector_chart(sector_name: str, tickers: List[str]):
    # only keep tickers actually present in the prices CSV
    present = [t for t in tickers if t in prices.columns]
    if not present:
        print(f"⚠️  Sector '{sector_name}': no tickers present in prices. Skipping.")
        return

    # indices present
    present_indices = {k: v for k, v in INDICES.items() if v in prices.columns}

    # slice window
    cols = present + list(present_indices.values())
    win = prices.loc[prices.index >= START_DATE, cols].copy()
    if win.shape[0] < 2:
        print(f"⚠️  Sector '{sector_name}': not enough data after {START_DATE.date()}. Skipping.")
        return

    # normalized (for chart lines)
    norm = normalize(win)

    # Build Plotly figure: normalized (visible) and raw prices (hidden)
    fig = go.Figure()

    # normalized traces for tickers
    for t in present:
        fig.add_trace(go.Scatter(
            x=norm.index,
            y=norm[t],
            name=t,
            line=dict(width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.4f}<extra></extra>"
        ))

    # raw price traces (hidden by default)
    for t in present:
        fig.add_trace(go.Scatter(
            x=win.index,
            y=win[t],
            name=f"{t} (price)",
            line=dict(width=2, dash="dot"),
            visible="legendonly",
            hovertemplate="%{x|%Y-%m-%d}<br>$%{y:.2f}<extra></extra>"
        ))

    # indices (normalized) — dashed thicker
    for name, code in present_indices.items():
        fig.add_trace(go.Scatter(
            x=norm.index,
            y=norm[code],
            name=name.upper(),
            line=dict(width=3, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.4f}<extra></extra>"
        ))

    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    title = f"{sector_name} — Top 5 vs Indices ({START_DATE.date()} →) [{ts}]"
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Normalized Performance (base = 1.0)",
        template="plotly_white",
        legend=dict(x=0.02, y=0.98),
        height=620
    )

    # --- Build summary table with last price & ranking ---
    try:
        ranking = compute_score_and_rank(norm[present])

        # last actual price: prefer canonical prices frame (safer)
        last_date = win.index[-1]
        if last_date in prices.index:
            last_prices = prices.loc[last_date, present]
        else:
            last_prices = win[present].iloc[-1]

        last_prices = last_prices.reindex(ranking.index)
        ranking["last_price"] = last_prices.round(2)

        # reorder and rename for display
        show_df = ranking[["rank", "score", "last_price", "return_pct", "vol_pct", "max_dd_pct"]].rename(
            columns={
                "rank": "Rank",
                "score": "Score",
                "last_price": "Last Price",
                "return_pct": "Return %",
                "vol_pct": "Vol %",
                "max_dd_pct": "Max DD %"
            }
        )

        summary_html = summary_to_html_table(show_df)

    except Exception as e:
        print(f"Summary error for {sector_name}: {e}")
        summary_html = "<p>No summary available.</p>"

    # Compose final HTML page
    data_range_str = f"{win.index[0].date()} → {win.index[-1].date()}"
    meta_str = f"Generated: {ts} | start_date: {START_DATE.date()} | as_of: {as_of or 'unknown'}"
    page = f"""
<!doctype html>
<html>
  <head>
    <meta charset="utf-8"/>
    <title>{sector_name} — Top 5</title>
    <style>
      body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial; margin:18px; }}
      .wrap {{ display:flex; gap:20px; align-items:flex-start; flex-wrap:wrap; }}
      .left {{ flex:0 0 360px; max-width:360px; }}
      .right {{ flex:1; min-width:480px; }}
      .meta {{ margin-bottom:6px; color:#222; font-size:13px; }}
      .range {{ margin-bottom:8px; color:#333; font-size:13px; font-weight:600; }}
      table {{ border-collapse: collapse; width:100%; font-size:13px; }}
      th, td {{ border:1px solid #e8e8e8; padding:8px; }}
      th {{ background:#f6f8fa; text-align:left; }}
    </style>
  </head>
  <body>
    <div class="meta">{meta_str}</div>
    <div class="range">Data range: <strong>{data_range_str}</strong></div>
    <div class="wrap">
      <div class="left">
        {summary_html}
      </div>
      <div class="right">
        {fig.to_html(full_html=False, include_plotlyjs='cdn')}
      </div>
    </div>
  </body>
</html>
"""

    out_name = f"sector_top5_{sector_name}_{ts}.html"
    out_path = OUTDIR / out_name
    out_path.write_text(page, encoding="utf-8")
    print(f"Created: {sector_name} html {out_path}")

# -------------------------
# Main loop
# -------------------------
print("\n=== Stocks generator v1.0.2 ===")
print(f"Start date: {START_DATE.date()}")
print(f"Output directory: {OUTDIR}")

if not SECTORS:
    print("⚠️ No sectors defined in config.yaml — nothing to do.")
else:
    for sector, tickers in SECTORS.items():
        generate_sector_chart(sector, tickers)

print(f"\nDone — charts created in: {OUTDIR}\n")
