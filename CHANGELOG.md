# Changelog

All notable changes to this project will be documented in this file.

## [v1.0.1] - 2025-02-15
### Added
- Introduced full normalization, volatility, max drawdown, and composite ranking logic.
- Added metadata tracking (`prices_metadata.json`) including `as_of`, `fetched_at`, and date ranges.
- Added summary table with Rank, Score, Last Price, Return %, Vol %, Max DD %.
- Added two‑column HTML layout (Left: summary, Right: plot).
- Added support for both `tickers:` and legacy `sectors:` in config.
- Added CLI parameters: `--start-date`, `--outdir`.

### Improved
- Safer normalization using first valid forward/backfilled price.
- More robust fetcher with retries and hybrid end-date logic.
- Better HTML formatting for summary table (alignment, stripes, clean borders).
- Cleaner internal code structure (helpers, metadata handling, config loading).
- Error handling for missing tickers, missing columns, or insufficient data.

### Fixed
- Removed duplicated metadata blocks in `fetch_prices.py`.
- Fixed alignment issues in summary table.
- Corrected ticker–price mismatch during last_price extraction.
- Fixed cases where summary table lost ticker names.

## [v1.0.0] - 2025-02-14
### Added
- Initial version of `fetch_prices.py` and `generate_charts.py`.
- Basic normalized charts for five sectors.
- Plotly visualizations with Nasdaq & Dow index overlays.
- Initial configuration structure (`config.yaml`).
