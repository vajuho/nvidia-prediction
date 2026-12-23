# Stock price forecast

Forecasts a stock's price 1 to 20 trading days ahead with 16 models, and checks every model against
the simplest guess: **the price stays the same**. Uses NVIDIA by default, but works with other stocks too.

A learning project, not financial advice.

## Why I built this

I built this project to improve my skills in agentic coding, machine learning and Python.
The goal is to learn, not to beat the market.

## Example

![NVDA forecast chart and model scores from December 2026](example_forecast.png)

**Top:** a forecast from the closing price on December 21, 2026. The range is wide, and it can still
miss: an earlier version said $111 to $140 for December 21, and the stock closed at $141.44.

**Bottom:** the main lesson. None of the models clearly beat "no change". Short-term stock moves are
close to random, so a model that can't beat the simple guess shouldn't be trusted.

A new run gives different scores, because the prices change every day.

## Setup

You need Python 3.12 or newer.

```bash
git clone https://github.com/vajuho/nvidia-prediction.git
cd nvidia-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On a Mac, also run `brew install libomp`, which XGBoost and LightGBM need.

## Run

Activate the environment first with `source .venv/bin/activate`. Then pick one:

| Command | What it does |
|---|---|
| `streamlit run app.py` | Opens a web page where you choose the stock and the number of days |
| `python nvidia_prediction.py` | Prints the results and saves a chart |
| `python test_forecast.py` | Runs 14 quick checks, no internet needed |

A forecast takes about 30 seconds.

## How it works

1. **Data:** downloads 6 years of daily prices from Yahoo Finance.
2. **Features:** turns them into about 120 numbers that describe trend, momentum, volatility and
   volume, using only past prices.
3. **Split by time:** the oldest 68% trains the models, the next 16% is for validation and the
   newest 16% is for testing. Gaps between the periods stop answers from leaking.
4. **Models:** trains 13 machine-learning models and 3 classic time-series models. An ensemble
   averages them, giving more weight to those that did better in validation.
5. **Likely range:** a Monte Carlo simulation creates 20,000 random price paths based on past moves.
   90% of them end inside the range.

To follow the code, start at `run()` in `nvidia_prediction.py`. It goes through these steps in order.

## Reading the scores

- **Error vs no change:** +5 means 5% less error than guessing "no change". Between -1 and +1 is a tie,
  and anything lower is worse than guessing.
- **Up/down right:** how often the direction was right. Compare it with always guessing "up", not with 50%.
- **Beware of luck:** with 16 models, some can look good by chance, even on random prices.

## Limitations

- The range assumes the stock is always about as jumpy as its 6-year average, so it is too narrow in
  wild markets. In a one-off test on 40 large US stocks from 2024 to 2026 (the script isn't in this
  repo), the 1-day range held about 87% of prices instead of 90%, and only about 80% in wild markets.
- The models learn only from the oldest 68% of the data, so they haven't trained on the last 20 months or so.
- Dates follow the US market calendar, so they can be slightly off for other markets.
- Tickers without trading volume, such as currency pairs, don't work.

## Data and licence

Prices come from Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance), which is not
affiliated with Yahoo and is meant for research and education. Check
[Yahoo's terms](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html) before using the data for
anything else.

The code is under the [MIT licence](LICENSE), which doesn't cover the data.
