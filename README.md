# Stock forecast (NVDA by default)

Predicts a stock's closing price a few trading days ahead with 16 models, gives a likely
price range from a Monte Carlo simulation, and, most importantly, checks every model against
the simplest guess: **"the price stays the same."**

A learning project, not financial advice.

## Setup (once)

You need Python 3.11 or newer and, on a Mac, Homebrew.

```bash
cd ~/Desktop/coding/nvdia_prediction
python3 -m venv .venv               # a private Python install for this project
source .venv/bin/activate           # use it in this terminal (the prompt shows "(.venv)")
pip install -r requirements.txt     # install the libraries
brew install libomp                 # Mac only: XGBoost and LightGBM need it
```

## Run

Open a terminal in this folder and run `source .venv/bin/activate` first. Then:

- **Web page:** `streamlit run app.py`. It opens in your browser. Pick a ticker, the number of
  days ahead and the number of simulations in the sidebar. The first run takes about 30
  seconds; results are cached for the rest of the day.
- **Terminal:** `python nvidia_prediction.py`. It prints the results and saves the chart
  to `nvidia_prediction.png`.

## Check that it works

`python test_forecast.py` runs four quick checks that need no internet (made-up prices):
targets line up with the right future day, features don't depend on the price level,
forecast dates skip holidays, and the scores behave.

## How to read the results

- **Likely range.** 90% of the simulated price paths (20,000 by default) end inside it. This is the most honest
  number on the page.
- **Error vs no change.** How much smaller each model's average error was than just guessing
  "same price as today", measured on the last ~10 months, which no model saw while training.
  Positive = better than the guess. Under +1% is a tie.
- **Up/down right.** How often a model called the direction correctly. Compare it with
  "always guess up" (shown under the chart), not with 50%.

On NVDA in December 2026, no model clearly beat "no change". That is normal: short-term stock
moves are close to random, and a forecaster that can't beat the simple guess shouldn't be trusted.

## How it works

1. **Data:** 6 years of daily prices from Yahoo Finance (`yfinance`).
2. **Features:** about 120 indicators (moving averages, RSI, MACD, volatility, volume...),
   each using only past prices. Dollar amounts are turned into ratios to the day's close,
   so a model trained on $20 prices still works at $200.
3. **Split by time:** 68% train, 16% validation, 16% test, with a gap as long as the
   forecast horizon between them so no training answer overlaps the next period.
4. **Models:** 13 machine-learning models predict the log-return; ARIMA, damped Holt and
   SARIMAX forecast the price directly. The ensemble weights each model by its
   *validation* error, so its test score isn't flattered.
5. **Monte Carlo:** normal daily moves plus occasional jumps, both estimated from past returns.

## Known limitations

- The forecast starts from the latest close Yahoo provides, which can lag a day or two.
- Forecast dates skip weekends and the regular US market holidays, so for non-US tickers
  the date can be off by a day or two.
- Prices are adjusted for splits *and* dividends (right for measuring returns), so older
  closes sit slightly below the published ones (about 0.4% for 2024 NVDA prices).
- The simulated range is a little wide: past jump days get normal daily noise on top.
- The simulation assumes the past 6 years' average drift continues, which for NVDA leans upward.
- The ML models train only on the training period; the most recent ~20 months are used for
  validation and testing, not for training.
- Results can change a little between runs, because some models train on several CPU threads.
  Repeated terminal runs matched exactly in testing; the web page differed by about 0.1%.
