#!/usr/bin/env python3
"""
Stocks generator — v1.0.1 (clean single-file replacement)

Usage:
  python src/generate_charts.py
  python src/generate_charts.py --start-date 2025-09-01 --outdir /path/to/outdir
"""

from pathlib import Path
from datetime import datetime
import argparse
import yaml
import pandas as pd
import numpy as np
import plotly.graph_objs as go
from typing import List

# -------------------------
# Paths / config
# -------------------------
ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config.yaml"

# -------------------------
# Load config
# -------------------------
if not CFG.exists():
    raise FileNotFoundError(f"Missing config file: {CFG}")

with open(CFG, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

# expected keys in config
SECTORS = cfg.get("sectors", {})
INDICES = cfg.get("indices", {"nasdaq": "^IXIC", "dow": "^DJI"})
DEFAULT_START = cfg.get("start_date", "2025-10-01")

# -------------------------
# CLI
# -------------------------
parser = argparse.ArgumentParser(description="Generate sector charts (Stocks v1.0.1)")
parser.add_argument("--start-date", type=str, default=DEFAULT_START, help="Start date (YYYY-MM-DD)")
parser.add_argument("--outdir", type=str, default=str(ROOT / "data" / "outputs_v1_1" / "Stocks_v1.0"), help="Output directory")
args = parser.parse_args()

START_DATE = pd.Timestamp(args.start_date)
OUTDIR = Path(args.outdir)
OUTDIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Load prices csv
# -------------------------
PRICES_CSV = ROOT / "data" / "prices_cleaned.csv"
if not PRICES_CSV.exists():
    raise FileNotFoundError(f"Missing prices CSV: {PRICES_CSV} (run fetch_prices.py first)")

prices = pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)
# make tz-naive to avoid comparison issues
prices.index = pd.to_datetime(prices.index).tz_localize(None)

# -------------------------
# Helpers: normalize, summary, scoring
# -------------------------
def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize series to 1.0 at first available date (df must have >0 rows)."""
    if df is None or df.shape[0] < 1:
        return df
    return df.div(df.iloc[0])

def compute_summary(norm_df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame with return_pct and vol_pct for each column."""
    if norm_df is None or norm_df.shape[0] < 2:
        return pd.DataFrame(columns=["return_pct", "vol_pct"])
    first = norm_df.iloc[0]
    last = norm_df.iloc[-1]
    returns = (last / first - 1.0) * 100.0
    daily = norm_df.pct_change().dropna(how="all")
    vol = daily.std() * (252 ** 0.5) * 100.0
    df = pd.DataFrame({"return_pct": returns, "vol_pct": vol})
    return df.round(2)

def compute_score_and_rank(norm_df: pd.DataFrame, w_ret=0.6, w_vol=0.3, w_dd=0.1) -> pd.DataFrame:
    """Compute return, vol, max drawdown, score and rank (1 = best)."""
    if norm_df is None or norm_df.shape[0] < 2:
        return pd.DataFrame(columns=["return_pct", "vol_pct", "max_dd_pct", "score", "rank"])

    first = norm_df.iloc[0]
    last = norm_df.iloc[-1]
    returns = (last / first - 1.0) * 100.0
    daily = norm_df.pct_change().dropna(how="all")
    vol = (daily.std() * (252 ** 0.5) * 100.0).fillna(0.0)

    dd = {}
    for col in norm_df.columns:
        s = norm_df[col].dropna()
        if s.empty:
            dd[col] = 0.0
            continue
        peak = s.cummax()
        drawdown = (s / peak) - 1.0
        max_dd = drawdown.min() * 100.0
        dd[col] = abs(max_dd)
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

def summary_to_html_table(summary: pd.DataFrame) -> str:
    """Render a neat HTML table for the summary DataFrame (sorted by rank)."""
    if summary is None or summary.empty:
        return "<p>No data available.</p>"

    if "rank" in summary.columns:
        summary = summary.sort_values("rank")

    html = ['<table style="border-collapse: collapse; width: 100%; font-size: 13px;">']
    html.append("<tr>"
                "<th style='border:1px solid #ccc; padding:6px; text-align:left;'>Rank</th>"
                "<th style='border:1px solid #ccc; padding:6px; text-align:left;'>Ticker</th>"
                "<th style='border:1px solid #ccc; padding:6px; text-align:right;'>Score</th>"
                "<th style='border:1px solid #ccc; padding:6px; text-align:right;'>Return %</th>"
                "<th style='border:1px solid #ccc; padding:6px; text-align:right;'>Vol %</th>"
                "<th style='border:1px solid #ccc; padding:6px; text-align:right;'>Max DD %</th>"
                "</tr>")

    for i, (ticker, row) in enumerate(summary.iterrows()):
        bg = "#ffffff" if i % 2 == 0 else "#fafafa"
        def fmt(x):
            if pd.isna(x) or x == "":
                return ""
            return f"{x:.2f}"
        html.append(
            f"<tr style='background:{bg};'>"
            f"<td style='border:1px solid #eee; padding:6px'>{row.get('rank','')}</td>"
            f"<td style='border:1px solid #eee; padding:6px'>{ticker}</td>"
            f"<td style='border:1px solid #eee; padding:6px; text-align:right;'>{fmt(row.get('score',''))}</td>"
            f"<td style='border:1px solid #eee; padding:6px; text-align:right;'>{fmt(row.get('return_pct',''))}</td>"
            f"<td style='border:1px solid #eee; padding:6px; text-align:right;'>{fmt(row.get('vol_pct',''))}</td>"
            f"<td style='border:1px solid #eee; padding:6px; text-align:right;'>{fmt(row.get('max_dd_pct',''))}</td>"
            f"</tr>"
        )
    html.append("</table>")
    return "\n".join(html)

# -------------------------
# Generate one sector page
# -------------------------
def generate_sector_chart(sector_name: str, tickers: List[str]):
    # filter only tickers present in prices
    present = [t for t in tickers if t in prices.columns]
    if not present:
        print(f"⚠️ Sector '{sector_name}': no tickers present in prices. Skipping.")
        return

    # indices to include (only those present)
    present_indices = {name: code for name, code in INDICES.items() if code in prices.columns}
    # slice window (start_date inclusive)
    window_cols = present + list(present_indices.values())
    win = prices.loc[prices.index >= START_DATE, window_cols].copy()
    if win.shape[0] < 2:
        print(f"⚠️ Sector '{sector_name}': not enough data after {START_DATE.date()}. Skipping.")
        return

    norm = normalize(win)

    # build plotly figure
    fig = go.Figure()
    for t in present:
        fig.add_trace(go.Scatter(x=norm.index, y=norm[t], name=t, line=dict(width=2)))
    for name, code in present_indices.items():
        fig.add_trace(go.Scatter(x=norm.index, y=norm[code], name=name.upper(), line=dict(width=3, dash="dash")))

    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    fig.update_layout(
        title=f"{sector_name} — Top 5 vs Indices ({START_DATE.date()} →) [{ts}]",
        xaxis_title="Date",
        yaxis_title="Normalized Performance (base = 1.0)",
        template="plotly_white",
        legend=dict(x=0.02, y=0.98),
        height=620,
    )

    # compute ranking & top5 for left column (only sector tickers)
    try:
        comp = compute_score_and_rank(norm[present])
    except Exception:
        comp = pd.DataFrame(columns=["return_pct", "vol_pct", "max_dd_pct", "score", "rank"])

    if not comp.empty:
        top5 = comp.nsmallest(5, "rank")
    else:
        top5 = comp.head(5)

    table_html = summary_to_html_table(top5[["return_pct", "vol_pct", "max_dd_pct", "score", "rank"]])

    plot_html = fig.to_html(include_plotlyjs="cdn", full_html=False)
    meta = f"Generated: {ts} | start_date: {START_DATE.date()}"

    # final single-page HTML
    page = f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8"/>
    <title>{sector_name} — Top 5 vs Indices</title>
    <style>
      body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial; margin:18px; }}
      .wrap {{ display:flex; gap:20px; align-items:flex-start; flex-wrap:wrap; }}
      .left {{ flex: 0 0 360px; max-width:360px; }}
      .right {{ flex: 1; min-width:420px; }}
      table {{ border-collapse: collapse; width:100%; font-size:13px; }}
      th, td {{ border: 1px solid #ddd; padding: 8px; }}
      th {{ background:#f6f8fa; }}
    </style>
  </head>
  <body>
    <div style="margin-bottom:8px;"><small>{meta}</small></div>
    <div class="wrap">
      <div class="left">{table_html}</div>
      <div class="right">{plot_html}</div>
    </div>
  </body>
</html>"""

    outname = f"sector_top5_{sector_name}_{ts}.html"
    outpath = OUTDIR / outname
    outpath.write_text(page, encoding="utf-8")
    print(f"Created: {sector_name} html {outpath}")

# -------------------------
# Main
# -------------------------
def main():
    print("\n=== Stocks generator v1.0.1 ===")
    print(f"Start date: {START_DATE.date()}")
    print(f"Output directory: {OUTDIR}")
    if not SECTORS:
        print("⚠️ No sectors defined in config.yaml — nothing to do.")
        return

    for sector, tickers in SECTORS.items():
        generate_sector_chart(sector, tickers)

    print(f"\nDone — charts created in: {OUTDIR}\n")

if __name__ == "__main__":
    main()
