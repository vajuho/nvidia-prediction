"""Quick checks that need no internet. Run:  python test_forecast.py"""

from datetime import datetime

import numpy as np
import pandas as pd

from nvidia_prediction import make_features, next_trading_days, score


def fake_prices(n=600, seed=0):
    """Made-up random-walk prices (not real market data)."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": rng.integers(1e6, 2e6, n).astype(float)}, index=idx)


def test_target_is_horizon_rows_ahead_even_with_a_zero_volume_day():
    raw = fake_prices()
    raw.iloc[400, raw.columns.get_loc("Volume")] = 0       # makes some features infinite
    raw.iloc[-1, raw.columns.get_loc("Volume")] = 0        # also on the newest day
    df, _ = make_features(raw, horizon=5)
    c = df["Close"].values
    known = df["target"].notna().values
    assert known.sum() == len(df) - 5 and not known[-5:].any()
    assert np.allclose(df["target"].values[known], np.log(c[5:] / c[:-5]))


def test_features_are_scale_free():
    raw = fake_prices()
    big = raw.copy()
    big[["Open", "High", "Low", "Close"]] *= 10             # same moves, 10x the price
    a, feats = make_features(raw, 5)
    b, _ = make_features(big, 5)
    level_free = [f for f in feats if f != "eom"]         # ease-of-movement is in price units
    assert np.allclose(a[level_free].values, b[level_free].values, rtol=1e-6, atol=1e-9)


def test_trading_days_skip_weekends_and_holidays():
    days = next_trading_days(pd.Timestamp("2026-12-23"), 3)
    assert [d.date() for d in days] == [datetime(2026, 12, 24).date(), datetime(2026, 12, 28).date(),
                                        datetime(2026, 12, 29).date()]
    # New Year 2028 is a Saturday: the market is open on Friday Dec 31, 2027
    assert next_trading_days(pd.Timestamp("2027-12-30"), 1)[0].date() == datetime(2027, 12, 31).date()


def test_baseline_scores_zero_and_perfect_scores_100():
    now, actual = np.array([10.0, 10, 10]), np.array([11.0, 9, 12])
    base_mae = np.mean(np.abs(actual - now))
    assert score(actual, now, now, base_mae)["Error vs no change"] == 0
    perfect = score(actual, actual, now, base_mae)
    assert perfect["Error vs no change"] == 100 and perfect["Up/down right"] == 100


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
