# CryptoScope AI — starter release

A local research dashboard for cryptocurrency market monitoring, historical data storage, and experimental forecasting.

## What it does
- Fetches the current top 100 cryptocurrencies by market cap from CoinGecko.
- Stores daily price, market-cap and volume history in a local SQLite database.
- Displays a searchable market table and interactive price/volume charts.
- Trains an experimental Random Forest model for a 30-day return estimate.
- Runs a 10-year Monte Carlo scenario simulation and shows percentile ranges.
- Exports snapshots, historical data and forecast tables to CSV.

## What it does not yet do
This starter release does **not** contain complete 2016–2026 data for every coin. You must download history for each coin, and API plan limits may restrict historical depth. It does not yet integrate on-chain, macroeconomic, sentiment, derivatives, or historical delisted-coin datasets. Those are listed transparently in the Research & data tab.

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract this ZIP.
3. Open Command Prompt in the extracted `cryptoscope_ai` folder.
4. Run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at the local address printed in the terminal.

## Run on macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## First use
1. Open the app.
2. Optionally add a CoinGecko Demo API key in the sidebar.
3. Click **Refresh top 100**.
4. Open **Coin explorer**, choose a coin and click **Download / update historical data**.
5. Open **AI forecast lab** and run the models.

## Data and forecast methodology
- Source: CoinGecko API. Review its current API terms, rate limits and historical-data access before large-scale collection.
- Database: `data/cryptoscope.db` (SQLite).
- Monte Carlo: geometric Brownian motion using annualized historical volatility and a drift estimate shrunk toward zero. Percentiles are scenarios, not confidence guarantees.
- ML: Random Forest with lagged returns, rolling volatility, moving-average distance and volume change. A chronological holdout provides a basic error metric.

## Critical research safeguards for the next release
- Store dated top-100 snapshots to prevent survivorship bias.
- Include delisted and failed tokens in historical universes.
- Use point-in-time data and avoid look-ahead leakage.
- Build walk-forward backtests and compare against buy-and-hold and simple baselines.
- Include fees, slippage, liquidity and token migration adjustments.
- Add separate data connectors for on-chain, macro, sentiment, derivatives and DeFi.
- Report prediction intervals and calibration, not just a single target price.

This is research software, not financial advice or an automated trading system.
