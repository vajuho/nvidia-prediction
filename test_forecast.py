"""Quick checks that need no internet. Run:  python test_forecast.py"""

from datetime import date, datetime
from unittest.mock import patch

import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import ExponentialSmoothing

import nvidia_prediction
from nvidia_prediction import (fit_ml, holt_forecasts, last_completed_day, load_prices, make_features,
                               ml_forecasts, ml_models, monte_carlo, next_trading_days, run, score,
                               split_by_time, stale_warning, time_series_forecasts)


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
    assert np.allclose(a[feats].values, b[feats].values, rtol=1e-6, atol=1e-9)


def test_features_do_not_peek_at_future_prices():
    raw = fake_prices()
    full, feats = make_features(raw, 5)
    cut, _ = make_features(raw.iloc[:-50], 5)               # same data without the last 50 days
    # A feature that needs tomorrow's price would be empty on the newest day, and that day dropped
    assert cut.index[-1] == raw.index[-51]
    assert np.allclose(full.loc[cut.index, feats].values, cut[feats].values, rtol=1e-6, atol=1e-9)


def test_split_is_in_time_order_with_gaps():
    train, val, test = split_by_time(1000, horizon=5)
    assert train[-1] + 5 < val[0] and val[-1] + 5 < test[0]  # no target reaches the next period
    assert test[-1] == 999


def test_neural_networks_do_not_memorise_noise():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(900, 100)), rng.normal(size=900)  # y has nothing to do with X
    for name, model, _ in ml_models():
        if name.startswith("MLP"):
            fit_ml(name, model, X, y, horizon=5)
            explained = 1 - np.mean((model.predict(X) - y) ** 2) / y.var()
            assert explained < 0.2, f"{name} explains {explained:.0%} of pure noise"


def test_holt_matches_statsmodels_and_does_not_peek():
    close = fake_prices()["Close"].values
    fit = ExponentialSmoothing(close[:400], trend="add", damped_trend=True).fit()
    ours = holt_forecasts(close, fit, np.array([399]), horizon=5)[0]
    assert np.isclose(ours, fit.forecast(5)[-1])


def test_forecasts_do_not_change_when_future_prices_do():
    raw = fake_prices()
    changed = raw.copy()
    changed.iloc[-50:, :4] *= np.linspace(1.5, 3, 50)[:, None]     # rewrite the last 50 days
    fast = [m for m in ml_models() if m[0] in ("BayesRidge", "KNN")]   # one per kind of scaling

    def forecasts(prices):
        df, feats = make_features(prices, 5)
        train, origins = np.arange(250), np.array([300, len(df) - 51])  # both before the change
        quiet = lambda msg: None
        with patch.object(nvidia_prediction, "ml_models", lambda: fast):
            out = ml_forecasts(df, feats, train, origins, 5, quiet)
        return out | time_series_forecasts(df["Close"].values, 250, origins, 5, quiet)

    before, after = forecasts(raw), forecasts(changed)
    assert {"BayesRidge", "KNN", "ARIMA", "Holt", "SARIMAX"} == set(before)
    for name in before:
        assert np.allclose(before[name], after[name], rtol=1e-6), f"{name} used future prices"


def test_run_scores_the_right_day_and_weights_on_validation_only():
    def fake_models(df, feats, train, origins, horizon, log):
        # The real price `horizon` days later, plus a known error: A is better in validation
        # ($1 off, then $3), B is better in the test period ($3 off, then $1)
        real = (df["Close"] * np.exp(df["target"])).fillna(100).values[origins]
        in_val = origins < int(df["target"].notna().sum() * 0.84)
        return {"A": real + np.where(in_val, 1, 3), "B": real + np.where(in_val, 3, 1)}

    with (patch.object(nvidia_prediction, "load_prices", lambda ticker: fake_prices(900)),
          patch.object(nvidia_prediction, "ml_forecasts", fake_models),
          patch.object(nvidia_prediction, "time_series_forecasts", lambda *args: {})):
        res = run("TEST", horizon=5, n_sim=100, log=lambda msg: None)
    assert np.isclose(res["weights"]["A"], 0.75) and np.isclose(res["weights"]["B"], 0.25)
    assert np.isclose(res["table"].loc["A", "MAE $"], 3) and np.isclose(res["table"].loc["B", "MAE $"], 1)


def test_very_new_stock_gives_a_clear_message():
    for n in [3, 20, 499]:
        with patch.object(nvidia_prediction, "load_prices", lambda ticker: fake_prices(n)):
            try:
                run("NEW", log=lambda msg: None)
                assert False, "should have stopped"
            except ValueError as e:
                assert f"only {n} days" in str(e)


def test_missing_newest_day_gives_a_warning():
    monday = pd.Timestamp("2026-12-21")
    with patch.object(nvidia_prediction, "last_completed_day", lambda: date(2026, 12, 21)):
        assert stale_warning(monday) is None
    with patch.object(nvidia_prediction, "last_completed_day", lambda: date(2026, 12, 22)):
        assert "Tue Dec 22" in stale_warning(monday)
    # Friday's close is still the newest one on a Sunday
    with patch.object(nvidia_prediction, "last_completed_day", lambda: date(2026, 12, 20)):
        assert stale_warning(pd.Timestamp("2026-12-18")) is None


def test_monte_carlo_spread_matches_past_moves():
    close = fake_prices(n=3000)["Close"]                    # daily moves of about 2%
    bands, _ = monte_carlo(close, horizon=5, n_sim=20_000)
    spread = np.log(bands[95][-1] / bands[5][-1])
    expected = 2 * 1.645 * 0.02 * np.sqrt(5)                # 90% range of a normal distribution
    assert 0.9 * expected < spread < 1.4 * expected


def test_unfinished_trading_day_is_left_out():
    assert last_completed_day(datetime(2026, 12, 22, 15, 19)) == date(2026, 12, 21)
    assert last_completed_day(datetime(2026, 12, 22, 16, 30)) == date(2026, 12, 22)
    raw = fake_prices()
    real = nvidia_prediction.yf.download, nvidia_prediction.last_completed_day
    try:                                                    # pretend the last row is still trading
        nvidia_prediction.yf.download = lambda *args, **kwargs: raw
        nvidia_prediction.last_completed_day = lambda: raw.index[-2].date()
        assert load_prices("TEST").index[-1] == raw.index[-2]
    finally:
        nvidia_prediction.yf.download, nvidia_prediction.last_completed_day = real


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
