{\rtf1\ansi\ansicpg1252\cocoartf2867
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 """\
fetch_prices.py\
Downloads stock/sector/index data based on config.yaml and saves prices_cleaned.csv.\
"""\
\
import yaml\
import pandas as pd\
import yfinance as yf\
from datetime import datetime, timedelta\
from pathlib import Path\
\
\
def load_config(path="config.yaml"):\
    with open(path, "r") as f:\
        return yaml.safe_load(f)\
\
\
def download_with_retries(tickers, start, end, attempts=3):\
    for attempt in range(1, attempts + 1):\
        try:\
            df = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)\
            if df is not None and len(df) > 0:\
                return df\
        except Exception as e:\
            print(f"Attempt \{attempt\}/\{attempts\} failed: \{e\}")\
    raise RuntimeError("Failed to download price data after multiple attempts.")\
\
\
def main():\
    cfg = load_config("config.yaml")\
\
    # Prepare output directory\
    out_dir = Path(cfg["out_base"])\
    out_dir.mkdir(parents=True, exist_ok=True)\
\
    sectors = cfg["sectors"]\
    indices = cfg["indices"]\
\
    # Collect all tickers\
    tickers = []\
    for sector, members in sectors.items():\
        tickers.extend(members)\
    tickers.extend(indices)\
    tickers = list(set(tickers))  # unique only\
\
    print(f"Total tickers to download: \{len(tickers)\}")\
    print(tickers)\
\
    # Date calculation\
    end_date = datetime.utcnow().date()\
    start_date = end_date - timedelta(days=cfg["download"]["days_history"])\
\
    print(f"Downloading from \{start_date\} to \{end_date\}...")\
\
    raw = download_with_retries(\
        tickers=tickers,\
        start=start_date.strftime("%Y-%m-%d"),\
        end=end_date.strftime("%Y-%m-%d"),\
        attempts=cfg["download"]["retry_attempts"],\
    )\
\
    # Handle multi-index columns\
    if isinstance(raw.columns, pd.MultiIndex) and "Adj Close" in raw.columns.levels[0]:\
        prices = raw["Adj Close"].copy()\
    else:\
        prices = raw.copy()\
\
    # Clean\
    prices = prices.dropna(how="all", axis=1)\
    prices = prices.sort_index()\
\
    out_csv = out_dir / "prices_cleaned.csv"\
    prices.to_csv(out_csv)\
\
    print(f"\\n\uc0\u10004 \u65039  Saved cleaned price file: \{out_csv\}")\
    print("Done.")\
\
\
if __name__ == "__main__":\
    main()}