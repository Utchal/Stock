#!/usr/bin/env python3
from pathlib import Path
from datetime import datetime, timedelta
import time
import json
import yaml
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config.yaml"

def load_config():
    with CFG.open() as f:
        return yaml.safe_load(f)

def build_ticker_list(cfg):
    tickers_cfg = cfg.get("tickers", {})
    tickers = []
    if isinstance(tickers_cfg, dict):
        for v in tickers_cfg.values():
            if isinstance(v, (list, tuple)):
                tickers.extend(v)
            elif isinstance(v, str):
                tickers.append(v)
    elif isinstance(tickers_cfg, (list, tuple)):
        tickers.extend(tickers_cfg)

    indices = cfg.get("indices", {})
    for idx in indices.values():
        if idx:
            tickers.append(idx)

    seen = set()
    out = []
    for t in tickers:
        s = str(t).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out

def with_retries(fn, retries=3, delay=2):
    for i in range(1, retries+1):
        try:
            return fn()
        except Exception as e:
            print(f"[fetch_prices] attempt {i} failed: {e}")
            if i == retries:
                raise
            time.sleep(delay * i)

def main():
    cfg = load_config()
    days = int(cfg.get("days", 400))

    cfg_start = cfg.get("start_date", None)
    if cfg_start:
        start = pd.to_datetime(cfg_start).date()
    else:
        start = (datetime.utcnow().date() - timedelta(days=days))

    today_utc = datetime.utcnow().date()
    end_request = today_utc + timedelta(days=1)

    tickers = build_ticker_list(cfg)
    if not tickers:
        raise SystemExit("No tickers found in config.yaml under 'tickers'")

    print(f"Downloading {len(tickers)} tickers from {start} to {end_request} (end exclusive)...")

    def _download():
        return yf.download(
            tickers,
            start=start.strftime("%Y-%m-%d"),
            end=end_request.strftime("%Y-%m-%d"),
            progress=False,
            threads=True,
            auto_adjust=True
        )

    raw = with_retries(_download, retries=3)

    if isinstance(raw.columns, pd.MultiIndex):
        top_levels = list(raw.columns.levels[0])
        if "Adj Close" in top_levels:
            prices = raw["Adj Close"].copy()
        elif "Close" in top_levels:
            prices = raw["Close"].copy()
        else:
            try:
                prices = raw.xs(raw.columns.levels[0][0], axis=1, level=0)
            except Exception:
                prices = raw.copy()
    else:
        prices = raw.copy()

    prices = prices.dropna(axis=1, how="all")

    if prices.empty:
        raise SystemExit("No price data returned after download.")

    # --- ensure tz-naive and compute canonical as_of ---
prices.index = pd.to_datetime(prices.index).tz_localize(None)

# canonical as_of = last available trading date in the fetched data
fetched_latest = prices.index.max().date()

# current UTC time, used to decide if today's data is partial
utc_now = datetime.utcnow()

# conservative cutoff (23:00 UTC) to assume EOD markets are complete
CUTOFF_HOUR_UTC = 23

# If yf returned data up to today but it's still early in UTC, treat as_of = yesterday
if fetched_latest == utc_now.date() and utc_now.hour < CUTOFF_HOUR_UTC:
    # fallback to previous calendar day available in prices (if present)
    # This avoids using partial intraday values for "as_of"
    try:
        prev_dates = prices.index.normalize().unique()
        # choose the latest date strictly before today if present
        prior = max(d for d in prev_dates if d.date() < utc_now.date()).date()
        as_of = prior
        print("⚠️  Warning: fetched data includes today but current UTC hour < cutoff -> using prior date as canonical as_of:", as_of)
    except Exception:
        # if no prior date (very unusual), still use fetched_latest but warn
        as_of = fetched_latest
        print("⚠️  Warning: could not find prior available date; using fetched_latest as_of (may be partial):", as_of)
else:
    as_of = fetched_latest

fetched_at = utc_now.strftime("%Y-%m-%dT%H%M%SZ")

# Save CSV
out_path = Path(cfg["data"]["prices_cache"])
out_path.parent.mkdir(parents=True, exist_ok=True)
prices.to_csv(out_path)

# Write metadata JSON (canonical)
meta = {
    "as_of": str(as_of),
    "fetched_at": fetched_at,
    "requested_end": end_request.strftime("%Y-%m-%d"),
    "requested_start": str(start),
    "tickers_count": len(prices.columns),
    "rows": int(prices.shape[0])
}
meta_path = out_path.parent / "prices_metadata.json"
with open(meta_path, "w") as fh:
    json.dump(meta, fh, indent=2)

print(f"Saved cleaned prices to {out_path} (shape={prices.shape})")
print(f"Saved metadata to {meta_path}")
print("Done.")
