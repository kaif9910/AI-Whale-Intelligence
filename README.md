# AI Whale Intelligence Terminal

AI Whale Intelligence Terminal is a Streamlit dashboard for tracking crypto market movement, headline sentiment, and short-term BUY / SELL / HOLD bias for BTC, ETH, SOL, XRP, and DOGE.

The project combines live hourly market candles, crypto news headlines, VADER sentiment analysis, and interactive Plotly charts in one dashboard.

---

## Live Demo

**[Open Live App → ai-whale-intelligence.streamlit.app](https://ai-whale-intelligence.streamlit.app/)**

---

## What It Does

- Fetches live hourly market candles (price + exchange volume) from Coinbase Exchange
- Fetches crypto headlines from CoinDesk RSS and matches coins using word-boundary regexes (avoiding false positives like `"sol"` in `"solution"` or `"eth"` in `"method"`)
- Scores headline sentiment with VADER NLP using consistent thresholds (`> 0.05` positive, `< -0.05` negative)
- Aligns news and market data by UTC hour
- Falls back gracefully to the last cached local CSV or per-coin realistic demo data when offline (without overwriting real cached CSVs with demo data)
- Escapes all external RSS/CSV content and validates `http`/`https` link schemes before rendering HTML
- Displays decimal-safe prices for low-price coins such as DOGE and XRP across both cards and Plotly hover tooltips
- Auto-refreshes live data on a configurable timer

## Project Structure

```text
.
|-- app.py                  # Main Streamlit dashboard
|-- styles.css              # Custom dashboard styling
|-- requirements.txt        # Pinned Python dependencies
|-- runtime.txt             # Python version hint for deployment
|-- .streamlit/
|   `-- config.toml         # Streamlit theme/server config
|-- .gitignore              # Ignored generated files
`-- README.md               # Project documentation
```

Generated runtime files are intentionally ignored:

```text
ai_master_data.csv
master_news_database.csv
master_news_database_*.csv
last_selected_coin.txt
```

## Setup

Clone the repository:

```bash
git clone https://github.com/kaif9910/AI-Whale-Intelligence.git
cd AI-Whale-Intelligence
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

## Run From Jupyter Notebook (Optional)

```python
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path.cwd()  # path to your cloned AI-Whale-Intelligence folder
APP_FILE = PROJECT_DIR / "app.py"

streamlit_process = subprocess.Popen([
    sys.executable,
    "-m",
    "streamlit",
    "run",
    str(APP_FILE),
    "--server.port",
    "8501",
])
```

To pre-select a starting coin for new browser sessions:

```python
(PROJECT_DIR / "last_selected_coin.txt").write_text("DOGE", encoding="utf-8")
```

## Dashboard Modes

- **Live fetch:** Fetches fresh Coinbase Exchange candles and CoinDesk RSS headlines. If live fetching fails, falls back to the last local CSV (if present) or per-coin demo data.
- **Local / Upload:** Reads a local CSV or user-uploaded master/news CSV files with schema validation and friendly error handling.

## Supported Coins

`BTC`, `ETH`, `SOL`, `XRP`, `DOGE`

Low-price coins (such as DOGE and XRP) use extra decimal precision in cards, deltas, and chart hover tooltips so values like `$0.183421` are never rounded to `$0.00`.

## Deployment

Ready for Streamlit Community Cloud:
1. Push the repository to GitHub (`main` branch).
2. Connect the repository in Streamlit Community Cloud with main file `app.py`.
3. No API keys are required.

## Notes on Signal Methodology

- Hourly **exchange volume** from Coinbase candles is used as a market-activity proxy (not wallet-level on-chain whale transfers).
- Coinbase candle endpoints do not report trade counts, so `Trades` is `0` in live fetch mode unless supplied via CSV upload.
- Sentiment-weighted news pressure shifts the bias score in the direction of the hour's headline sentiment rather than always adding bullish weight.

## Disclaimer

This project is for education, research, and dashboard-building practice. It is not financial advice. Crypto markets are volatile, and heuristic or sentiment outputs should not be used as the sole basis for trading decisions.
