"""
Predict a stock's closing price a few trading days ahead.

16 models each predict the price `horizon` days ahead, and an ensemble (a weighted
average) combines them. Every model is scored against
the simplest possible guess, "the price stays the same" (the no-change baseline):
if a model can't beat that on past data, its forecast isn't worth much.
A Monte Carlo simulation gives the likely range.

Run in the terminal:   python nvidia_prediction.py     (prints results, saves a PNG)
Run as a web page:     streamlit run app.py
"""

import itertools
import os
import warnings
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, nearest_workday, sunday_to_monday, GoodFriday,
                                    USMartinLutherKingJr, USPresidentsDay, USMemorialDay,
                                    USLaborDay, USThanksgivingDay)
import matplotlib
matplotlib.use("Agg")                     # draw to files/web, no desktop window
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
import ta
import xgboost as xgb
import lightgbm as lgb
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import RobustScaler, StandardScaler, QuantileTransformer
from sklearn.ensemble import (GradientBoostingRegressor, ExtraTreesRegressor,
                              RandomForestRegressor, HistGradientBoostingRegressor)
from sklearn.linear_model import BayesianRidge, HuberRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor

warnings.filterwarnings("ignore")
PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]


def last_completed_day(now=None):
    """The latest date whose US trading day is over (after 16:15 New York time, today counts)."""
    now = now or datetime.now(ZoneInfo("America/New_York"))
    done = now.time() >= time(16, 15)
    return now.date() if done else now.date() - timedelta(days=1)


def load_prices(ticker, years=6):
    """Daily prices from Yahoo Finance, completed trading days only."""
    if not ticker or any(ch in ticker for ch in " ,;"):
        raise ValueError("Enter one ticker symbol, e.g. NVDA.")
    end = datetime.today() + timedelta(days=1)          # include today's close if there is one
    start = end - timedelta(days=years * 365 + 60)
    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"No price data came back for '{ticker}'. Check the ticker symbol and your "
                         "internet connection. Yahoo may also be limiting requests; try again later.")
    raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
    raw = raw[PRICE_COLS].dropna()
    # While the market is open, Yahoo's newest row is a price so far, not a close: leave it out
    raw = raw[raw.index.date <= last_completed_day()]
    if (raw["Volume"] == 0).all():
        raise ValueError(f"'{ticker}' has no trading volume data, which the models need.")
    # Round to cents: Yahoo's adjusted prices wobble in the 5th decimal between downloads.
    # Rounding removes most of that, but a few prices can still land one cent apart, so scores
    # may differ very slightly between runs. Prices that have been under $10 keep 4 decimals,
    # because a cent is a big step for them.
    decimals = 2 if raw["Close"].min() >= 10 else 4
    return raw.round({col: decimals for col in ["Open", "High", "Low", "Close"]})


def make_features(raw, horizon):
    """Add ~120 indicators that use only past and present prices (no peeking ahead)."""
    df = raw.copy()
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

    # Trend: returns over p days, moving averages (sma/ema), price relative to them (rsma/rema),
    # Bollinger bands (bb_) and RSI
    for p in [1, 2, 3, 5, 10, 20, 60]:
        df[f"ret{p}"] = c.pct_change(p)
        df[f"lret{p}"] = np.log(c / c.shift(p))
    for w in [5, 10, 20, 50, 100, 200]:
        df[f"sma{w}"] = c.rolling(w).mean()
        df[f"ema{w}"] = c.ewm(span=w, adjust=False).mean()
        df[f"rsma{w}"] = c / df[f"sma{w}"]
        df[f"rema{w}"] = c / df[f"ema{w}"]
    for dev in [1.5, 2.0, 2.5]:
        bb, tag = ta.volatility.BollingerBands(c, window=20, window_dev=dev), str(dev).replace(".", "")
        df[f"bb_up{tag}"], df[f"bb_lo{tag}"] = bb.bollinger_hband(), bb.bollinger_lband()
        df[f"bb_mid{tag}"], df[f"bb_p{tag}"] = bb.bollinger_mavg(), bb.bollinger_pband()
        df[f"bb_w{tag}"] = (df[f"bb_up{tag}"] - df[f"bb_lo{tag}"]) / df[f"bb_mid{tag}"]
    for w in [7, 14, 21, 28]:
        df[f"rsi{w}"] = ta.momentum.RSIIndicator(c, window=w).rsi()

    # Momentum: is the price rising or falling, and how fast?
    st = ta.momentum.StochasticOscillator(h, l, c)
    df["stoch_k"], df["stoch_d"] = st.stoch(), st.stoch_signal()
    mc = ta.trend.MACD(c)
    df["macd"], df["macd_sig"], df["macd_diff"] = mc.macd(), mc.macd_signal(), mc.macd_diff()
    df["cci"] = ta.trend.CCIIndicator(h, l, c).cci()
    df["williams"] = ta.momentum.WilliamsRIndicator(h, l, c).williams_r()
    df["roc"] = ta.momentum.ROCIndicator(c, window=10).roc()
    df["tsi"] = ta.momentum.TSIIndicator(c).tsi()
    df["mfi"] = ta.volume.MFIIndicator(h, l, c, v).money_flow_index()
    df["ppo"] = ta.momentum.PercentagePriceOscillator(c).ppo()
    df["kama"] = ta.momentum.KAMAIndicator(c).kama()

    # Trend strength and direction (dpo = detrended price, mi = mass index)
    adx = ta.trend.ADXIndicator(h, l, c)
    df["adx"], df["adx_p"], df["adx_n"] = adx.adx(), adx.adx_pos(), adx.adx_neg()
    ar = ta.trend.AroonIndicator(h, l)
    df["aroon_up"], df["aroon_dn"] = ar.aroon_up(), ar.aroon_down()
    df["aroon_osc"] = df["aroon_up"] - df["aroon_dn"]
    ich = ta.trend.IchimokuIndicator(h, l)
    df["ich_a"], df["ich_b"] = ich.ichimoku_a(), ich.ichimoku_b()
    df["dpo"] = ta.trend.DPOIndicator(c).dpo()
    df["trix"] = ta.trend.TRIXIndicator(c).trix()
    df["mi"] = ta.trend.MassIndex(h, l).mass_index()

    # Volatility: how much the price swings (dc_w/kc_w = channel widths, rvol = yearly volatility)
    df["atr"] = ta.volatility.AverageTrueRange(h, l, c).average_true_range()
    df["atr_pct"] = df["atr"] / c
    df["ulcer"] = ta.volatility.UlcerIndex(c).ulcer_index()
    dc = ta.volatility.DonchianChannel(h, l, c)
    df["dc_w"] = (dc.donchian_channel_hband() - dc.donchian_channel_lband()) / c
    kc = ta.volatility.KeltnerChannel(h, l, c)
    df["kc_w"] = (kc.keltner_channel_hband() - kc.keltner_channel_lband()) / c
    for w in [5, 10, 20, 60]:
        df[f"rvol{w}"] = df["ret1"].rolling(w).std() * np.sqrt(252)
    df["vol_ratio"] = df["rvol5"] / df["rvol20"]
    df["vol_z20"] = (df["rvol5"] - df["rvol20"]) / df["rvol20"].rolling(60).std()

    # Volume: how heavily the stock is traded
    df["obv"] = ta.volume.OnBalanceVolumeIndicator(c, v).on_balance_volume()
    df["vwap"] = (v * (h + l + c) / 3).cumsum() / v.cumsum()
    df["cmf"] = ta.volume.ChaikinMoneyFlowIndicator(h, l, c, v).chaikin_money_flow()
    df["eom"] = ta.volume.EaseOfMovementIndicator(h, l, v).ease_of_movement()
    df["vol_rat20"] = v / v.rolling(20).mean()
    df["obv_ratio"] = df["obv"] / df["obv"].rolling(20).mean().replace(0, 1)

    # Calendar: sine and cosine pairs, so that December sits next to January
    dow, month, quarter, doy = df.index.dayofweek, df.index.month, df.index.quarter, df.index.dayofyear
    for name, val, period in [("wk", dow, 5), ("yr", doy, 365.25), ("mo", month, 12), ("q", quarter, 4)]:
        df[f"sin_{name}"] = np.sin(2 * np.pi * val / period)
        df[f"cos_{name}"] = np.cos(2 * np.pi * val / period)

    # Shape of the day's price bar, and the previous days
    o = df["Open"]
    df["hl_ratio"] = (h - l) / c
    df["co_ratio"] = (c - o) / o
    df["gap"] = (o - c.shift(1)) / c.shift(1)
    df["shadow_up"] = (h - np.maximum(o, c)) / c
    df["shadow_dn"] = (np.minimum(o, c) - l) / c
    df["body"] = (c - o).abs() / c
    for lag in [1, 2, 3, 5, 10]:
        df[f"lag_close{lag}"] = c.shift(lag)
        df[f"lag_ret{lag}"] = df["ret1"].shift(lag)

    # Dollar amounts become ratios to today's close, so the models see the same scale
    # whether the stock trades at $15 or $200 (tree models can't extrapolate past
    # the prices they were trained on).
    level = [col for col in df.columns if col.startswith(
        ("sma", "ema", "bb_up", "bb_lo", "bb_mid", "lag_close", "ich_", "macd"))] + ["kama", "vwap", "dpo"]
    df[level] = df[level].div(c, axis=0)
    df["eom"] = df["eom"] / c ** 2               # ease of movement is in dollars squared
    df = df.drop(columns=["obv", "atr"])         # kept as obv_ratio and atr_pct

    feats = [col for col in df.columns if col not in PRICE_COLS]
    # Drop unusable days first (e.g. a zero-volume day makes some features infinite), so the
    # targets, forecasts and scores all count the same rows. If a day in the middle is dropped,
    # the few targets that cross it span one extra trading day.
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
    # Target: log-return from today's close to the close `horizon` trading days later.
    # It is empty for the last `horizon` days; those rows are kept for the live forecast.
    df["target"] = np.log(df["Close"].shift(-horizon) / df["Close"])
    return df, feats


def ml_models():
    """(name, model, which inputs it gets: 's' = robust-scaled, 'q' = quantile-normalised).

    The settings are fixed, not tuned for each stock. The three MLPs (neural networks) are kept
    small, with a high `alpha` (a penalty on large weights), because about 900 training days are
    few enough for a big network to memorise."""
    mlp = dict(solver="adam", alpha=100, learning_rate_init=1e-3)
    return [
        ("XGBoost", xgb.XGBRegressor(n_estimators=1500, learning_rate=0.015, max_depth=7,
            subsample=0.8, colsample_bytree=0.75, min_child_weight=3, reg_alpha=0.05,
            reg_lambda=1.2, gamma=0.1, early_stopping_rounds=50, random_state=42, verbosity=0), "s"),
        ("LightGBM", lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.015, max_depth=8,
            num_leaves=63, subsample=0.8, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=1.0,
            min_child_samples=10, random_state=42, verbose=-1), "s"),
        ("HistGBM", HistGradientBoostingRegressor(max_iter=500, learning_rate=0.03, max_depth=7,
            min_samples_leaf=10, l2_regularization=0.1, early_stopping=True,
            random_state=42), "s"),
        ("GradBoost", GradientBoostingRegressor(n_estimators=600, learning_rate=0.02, max_depth=5,
            subsample=0.8, min_samples_leaf=5, loss="huber", random_state=42), "s"),
        ("ExtraTrees", ExtraTreesRegressor(n_estimators=400, max_depth=15, n_jobs=-1, random_state=42), "s"),
        ("RandomForest", RandomForestRegressor(n_estimators=300, max_depth=12, n_jobs=-1, random_state=42), "s"),
        ("SVR", SVR(kernel="rbf", C=200, epsilon=0.005, gamma="scale"), "q"),
        ("BayesRidge", BayesianRidge(max_iter=500), "q"),
        ("HuberReg", HuberRegressor(epsilon=1.35, max_iter=500, alpha=0.001), "q"),
        ("KNN", KNeighborsRegressor(n_neighbors=7, weights="distance", n_jobs=-1), "s"),
        ("MLP-Deep", MLPRegressor(hidden_layer_sizes=(32, 16, 8), activation="relu", random_state=42, **mlp), "q"),
        ("MLP-Wide", MLPRegressor(hidden_layer_sizes=(64,), activation="tanh", random_state=7, **mlp), "q"),
        ("MLP-Mid", MLPRegressor(hidden_layer_sizes=(32, 16), activation="logistic", random_state=13, **mlp), "q"),
    ]


def fit_ml(name, model, X, y, horizon):
    """XGBoost, LightGBM, HistGBM and the MLPs decide when to stop on the last 15% of the training
    rows, leaving the validation set untouched for the ensemble weights."""
    if name not in ("XGBoost", "LightGBM", "HistGBM") and not name.startswith("MLP"):
        model.fit(X, y)
        return
    cut = int(len(X) * 0.85)
    fit_rows, stop_rows = slice(0, cut - horizon), slice(cut, len(X))
    eval_set = [(X[stop_rows], y[stop_rows])]
    if name == "XGBoost":
        model.fit(X[fit_rows], y[fit_rows], eval_set=eval_set, verbose=False)
    elif name == "HistGBM":
        model.fit(X[fit_rows], y[fit_rows], X_val=X[stop_rows], y_val=y[stop_rows])
    elif name.startswith("MLP"):
        fit_mlp(model, X[fit_rows], y[fit_rows], X[stop_rows], y[stop_rows])
    else:
        model.fit(X[fit_rows], y[fit_rows], eval_set=eval_set,
                  callbacks=[lgb.early_stopping(50, verbose=False)])


def fit_mlp(model, X, y, X_stop, y_stop, max_epochs=200, patience=20):
    """Train a neural network one pass (epoch) at a time and keep the version that did best on
    the stop rows. Give up after `patience` passes without improvement (early stopping)."""
    best_error, best_epoch = np.inf, 0
    for epoch in range(max_epochs):
        model.partial_fit(X, y)
        error = np.mean((model.predict(X_stop) - y_stop) ** 2)
        if error < best_error:
            best_error, best_epoch = error, epoch
            best_weights = [w.copy() for w in model.coefs_], [b.copy() for b in model.intercepts_]
        elif epoch - best_epoch >= patience:
            break
    model.coefs_, model.intercepts_ = best_weights


def holt_forecasts(close, fit, origins, horizon):
    """Damped Holt trend: run its update rule once over all prices, then read off the
    `horizon`-step forecast made at each origin day (using only prices up to that day)."""
    p = fit.params
    a, b, phi = p["smoothing_level"], p["smoothing_trend"], p["damping_trend"]
    level, trend = p["initial_level"], p["initial_trend"]
    damp_sum = sum(phi ** k for k in range(1, horizon + 1))
    out = np.empty(len(close))
    for t, y in enumerate(close):
        prev = level
        level = a * y + (1 - a) * (prev + phi * trend)
        trend = b * (level - prev) + (1 - b) * phi * trend
        out[t] = level + damp_sum * trend
    return out[origins]


def statespace_forecasts(res, close, origins, horizon):
    """Re-run a fitted ARIMA/SARIMAX on prices up to each origin (same parameters,
    no refitting) and take its forecast `horizon` days ahead."""
    return np.array([res.apply(close[: t + 1]).forecast(horizon)[-1] for t in origins])


def score(actual, pred, now, base_mae):
    mae = np.mean(np.abs(actual - pred))
    moved = pred != now
    hit = np.mean(np.sign(pred - now)[moved] == np.sign(actual - now)[moved]) if moved.any() else np.nan
    return {
        "Error vs no change": (1 - mae / base_mae) * 100,     # +5 = 5% smaller error than baseline
        "Up/down right": hit * 100,
        "MAE $": mae,
        "RMSE $": np.sqrt(np.mean((actual - pred) ** 2)),
        "MAPE %": np.mean(np.abs(actual - pred) / actual) * 100,
    }


def monte_carlo(close, horizon, n_sim, seed=42):
    """Simulate price paths: normal daily moves plus occasional jumps (Merton jump-diffusion),
    with both parts estimated from past daily returns."""
    r = np.log(close).diff().dropna().values
    is_jump = np.abs(r) > 2 * r.std()
    mu, sig = r[~is_jump].mean(), r[~is_jump].std()
    lam = is_jump.mean()                                   # chance of a jump on a given day
    mu_j, sig_j = r[is_jump].mean(), r[is_jump].std()

    rng = np.random.default_rng(seed)
    n_jumps = rng.poisson(lam, (n_sim, horizon))
    jumps = rng.normal(mu_j * n_jumps, sig_j * np.sqrt(n_jumps))
    steps = mu + sig * rng.standard_normal((n_sim, horizon)) + jumps
    paths = close.iloc[-1] * np.exp(np.cumsum(steps, axis=1))
    bands = {q: np.percentile(paths, q, axis=0) for q in [5, 25, 50, 75, 95]}
    return bands, (paths[:, -1] > close.iloc[-1]).mean() * 100


class USMarketHolidays(AbstractHolidayCalendar):
    """Days the New York stock exchanges are closed (the regular yearly holidays)."""
    rules = [
        # New Year on a Saturday is not made up on the Friday before (the market stays open)
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def next_trading_days(start, n):
    """The next n US trading days after `start` (skips weekends and market holidays)."""
    holidays = set(USMarketHolidays().holidays(start, start + timedelta(days=n * 2 + 14)))
    days, d = [], start
    while len(days) < n:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in holidays:
            days.append(d)
    return days


def stale_warning(last_date):
    """A warning if a trading day after `last_date` is already over, otherwise None.

    Yahoo sometimes leaves a day empty for a while. The forecast then starts from an older price."""
    next_day = next_trading_days(last_date, 1)[0]
    if next_day.date() > last_completed_day():
        return None
    return (f"Yahoo has no usable price for {next_day:%a %b %d} yet, so this forecast starts from "
            f"an older close ({last_date:%a %b %d}). Try again later.")


def split_by_time(n_days, horizon):
    """Row numbers for training (68%), validation (16%) and test (16%), oldest first.

    A gap of `horizon` days after training and validation stops their targets, which look
    `horizon` days ahead, from overlapping the next period."""
    val_start, test_start = int(n_days * 0.68), int(n_days * 0.84)
    train = np.arange(0, val_start - horizon)
    val = np.arange(val_start, test_start - horizon)
    test = np.arange(test_start, n_days)
    return train, val, test


def ml_forecasts(df, feats, train, origins, horizon, log):
    """Train each machine-learning model on the `train` rows, then forecast from every
    row in `origins`. Returns {model name: forecast prices}."""
    X, y, close = df[feats].values, df["target"].values, df["Close"].values

    # The scalers learn from training rows only; using later rows would be peeking ahead
    robust = RobustScaler().fit(X[train])
    quantile = QuantileTransformer(output_distribution="normal", random_state=42).fit(robust.transform(X[train]))
    target_scaler = StandardScaler().fit(y[train, None])
    X_robust = robust.transform(X)
    inputs = {"s": X_robust, "q": quantile.transform(X_robust)}
    y_train = target_scaler.transform(y[train, None]).ravel()

    forecasts = {}
    for name, model, kind in ml_models():
        log(f"  training {name}")
        fit_ml(name, model, inputs[kind][train], y_train, horizon)
        scaled = model.predict(inputs[kind][origins])
        log_return = target_scaler.inverse_transform(scaled[:, None]).ravel()
        forecasts[name] = close[origins] * np.exp(log_return)
    return forecasts


def time_series_forecasts(close, n_train, origins, horizon, log):
    """Fit ARIMA, Holt and SARIMAX on the first `n_train` prices, then forecast from every
    row in `origins`. Returns {model name: forecast prices}."""
    log("  training ARIMA, Holt, SARIMAX")
    train_close = close[:n_train]
    forecasts = {}

    # Try nine ARIMA settings and keep the one with the lowest AIC (good fit, few parameters)
    best = None
    for order in itertools.product([1, 2, 3], [1], [1, 2, 3]):
        try:
            fitted = ARIMA(train_close, order=order).fit()
            if best is None or fitted.aic < best.aic:
                best = fitted
        except Exception:
            pass                                            # this setting didn't fit; try the next
    if best is not None:
        forecasts["ARIMA"] = statespace_forecasts(best, close, origins, horizon)

    holt = ExponentialSmoothing(train_close, trend="add", damped_trend=True).fit()
    forecasts["Holt"] = holt_forecasts(close, holt, origins, horizon)

    try:
        sarimax = SARIMAX(train_close, order=(2, 1, 2), seasonal_order=(1, 1, 1, 5)).fit(disp=False, maxiter=200)
        forecasts["SARIMAX"] = statespace_forecasts(sarimax, close, origins, horizon)
    except Exception as e:
        log(f"  SARIMAX skipped: {e}")
    return forecasts


def ensemble_weights(actual, forecasts):
    """Give each model a weight of 1 / its error (RMSE), scaled so the weights add up to 1."""
    inverse = {name: 1 / np.sqrt(np.mean((actual - pred) ** 2)) for name, pred in forecasts.items()}
    total = sum(inverse.values())
    return {name: value / total for name, value in inverse.items()}


def run(ticker="NVDA", horizon=5, n_sim=20_000, log=print):
    """The whole forecast, step by step. Returns a dict with everything the charts and text need."""
    # 1. Prices and features
    log(f"Downloading {ticker} prices...")
    raw = load_prices(ticker)
    if len(raw) < 500:                                      # too few rows to even calculate the features
        raise ValueError(f"{ticker} has only {len(raw)} days of prices; the models need about 3 years.")
    df, feats = make_features(raw, horizon)
    close = df["Close"].values
    n_known = int(df["target"].notna().sum())               # days whose future price we know
    if n_known < 500:
        raise ValueError(f"Only {n_known} usable days for {ticker}; need at least 500.")

    # 2. Split by time
    train, val, test = split_by_time(n_known, horizon)
    today = np.array([len(df) - 1])                         # the live forecast starts here
    log(f"{len(df)} days, {len(feats)} features. Train {len(train)}, validation {len(val)}, test {len(test)}.")

    # 3. Train the models and forecast from every validation day, every test day and today
    origins = np.concatenate([val, test, today])
    forecasts = ml_forecasts(df, feats, train, origins, horizon, log)
    forecasts.update(time_series_forecasts(close, val[0], origins, horizon, log))
    for name in [k for k, pred in forecasts.items() if not np.isfinite(pred).all()]:
        log(f"  {name} dropped: it produced invalid numbers")
        del forecasts[name]
    val_pred = {k: pred[:len(val)] for k, pred in forecasts.items()}
    test_pred = {k: pred[len(val):-1] for k, pred in forecasts.items()}
    future = {k: float(pred[-1]) for k, pred in forecasts.items()}

    # 4. Ensemble: weights from validation error only, so its test score stays honest
    weights = ensemble_weights(close[val + horizon], val_pred)
    test_pred["Ensemble"] = sum(weights[k] * test_pred[k] for k in weights)
    future["Ensemble"] = sum(weights[k] * future[k] for k in weights)

    # 5. Score everything on the test period against "the price stays the same"
    now, actual = close[test], close[test + horizon]
    base_mae = np.mean(np.abs(actual - now))
    scores = {k: score(actual, pred, now, base_mae) for k, pred in test_pred.items()}
    scores["No change (baseline)"] = score(actual, now, now, base_mae)
    table = pd.DataFrame(scores).T.sort_values("Error vs no change", ascending=False)

    # 6. Likely range
    log(f"Monte Carlo ({n_sim:,} paths)...")
    bands, prob_up = monte_carlo(df["Close"], horizon, n_sim)

    last_date = df.index[-1]
    return {
        "ticker": ticker, "horizon": horizon, "n_sim": n_sim,
        "last_date": last_date, "last_close": float(close[-1]), "warning": stale_warning(last_date),
        "future_dates": next_trading_days(last_date, horizon),
        "history": df["Close"].iloc[-65:],
        "forecasts": future, "weights": weights, "table": table,
        "bands": bands, "prob_up": prob_up,
        "test_start": df.index[test[0]], "test_end": df.index[test[-1]], "test_days": len(test),
        "test_up_share": np.mean(actual > now) * 100,
    }


INK, MUTED, ACCENT, BAND = "#1a1a1a", "#8a8a8a", "#76b900", "#76b900"


def _style(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_forecast(res, ax=None):
    """Last ~3 months of prices, then the forecast with its likely range."""
    fig, ax = (plt.subplots(figsize=(10, 4.8)) if ax is None else (ax.figure, ax))
    _style(ax)
    hist, last, b = res["history"], res["last_close"], res["bands"]
    dates = [res["last_date"]] + list(res["future_dates"])
    band = lambda q: [last] + list(b[q])

    ax.plot(hist.index, hist.values, color=INK, lw=1.6)
    ax.fill_between(dates, band(5), band(95), color=BAND, alpha=0.15, lw=0)
    ax.fill_between(dates, band(25), band(75), color=BAND, alpha=0.30, lw=0)
    ax.plot([dates[0], dates[-1]], [last, last], color=MUTED, lw=1, ls=":")
    ens = res["forecasts"]["Ensemble"]
    ax.plot([dates[0], dates[-1]], [last, ens], color=ACCENT, lw=2.2)
    ax.scatter([dates[-1]], [ens], color=ACCENT, s=40, zorder=3)

    # Labels to the right of the forecast, nudged apart so they never overlap
    labels = sorted([
        (b[5][-1], f"${b[5][-1]:,.0f}  bottom of 90% range", MUTED, "normal"),
        (last, f"${last:,.2f}  no change", MUTED, "normal"),
        (ens, f"${ens:,.2f}  models", ACCENT, "bold"),
        (b[95][-1], f"${b[95][-1]:,.0f}  top of 90% range", MUTED, "normal"),
    ])
    lo_y, hi_y = min(hist.min(), b[5][-1]), max(hist.max(), b[95][-1])
    gap, placed = (hi_y - lo_y) * 0.06, []
    for y, text, color, weight in labels:
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.text(dates[-1] + timedelta(days=2), y, text, color=color, va="center",
                fontsize=9, fontweight=weight)
    ax.set_xlim(hist.index[0], dates[-1] + timedelta(days=22))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.grid(axis="y", color="#eeeeee")
    return fig


def plot_scores(res, ax=None):
    """How much smaller (or bigger) each model's test error was than the no-change guess."""
    t = res["table"].drop("No change (baseline)")["Error vs no change"].sort_values()
    fig, ax = (plt.subplots(figsize=(10, 0.32 * len(t) + 1)) if ax is None else (ax.figure, ax))
    _style(ax)
    colors = [ACCENT if v > 0 else "#c9c9c9" for v in t.values]
    floor = -50                                       # bars worse than this are cut off
    lo, hi = max(min(t.min(), 0), floor), max(t.max(), 0)
    pad = (hi - lo) * 0.12 + 1
    shown = t.clip(lower=lo - pad)
    ax.barh(t.index, shown.values, color=colors, height=0.65)
    ax.axvline(0, color=INK, lw=1)
    for i, (v, s) in enumerate(zip(t.values, shown.values)):
        if v < lo:                                    # cut-off bar: value inside its end
            ax.text(s + 0.5, i, f"{v:+.0f}%", va="center", ha="left", fontsize=8.5, color=INK)
        else:
            label = f"{v:+.1f}%" if abs(v) >= 0.1 else f"{v:+.2f}%"
            ax.text(v + (0.3 if v >= 0 else -0.3), i, label, va="center",
                    ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    ax.set_xlim(lo - pad, hi + pad)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    ax.set_xlabel("← worse than no change      error compared with 'no change'      better →",
                  color=MUTED, fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=9, colors=INK)
    return fig


def headline(res):
    ens, last = res["forecasts"]["Ensemble"], res["last_close"]
    end = res["future_dates"][-1].strftime("%a %b %d")
    return (f"{res['ticker']} by {end}: likely ${res['bands'][5][-1]:,.0f}–${res['bands'][95][-1]:,.0f}, "
            f"models say ${ens:,.2f} ({(ens - last) / last * 100:+.1f}%)")


def verdict(res):
    t = res["table"].drop(["No change (baseline)", "Ensemble"])
    winners = t[t["Error vs no change"] >= 1]        # under 1% better counts as a tie
    period = f"{res['test_start']:%b %Y}–{res['test_end']:%b %Y}"
    if winners.empty:
        return f"No model clearly beat 'no change' on test data ({period})"
    # Test periods overlap (Monday to Monday, Tuesday to Tuesday...), so there is far less
    # evidence than there are test days. Even on random prices some models often "win".
    separate = res["test_days"] // res["horizon"]
    return (f"{len(winners)} of {len(t)} models beat 'no change' on test data ({period}),\n"
            f"but it could be luck: that is only about {separate} separate {res['horizon']}-day periods")


if __name__ == "__main__":
    res = run()
    last, fc = res["last_close"], res["forecasts"]
    if res["warning"]:
        print(f"\nWARNING: {res['warning']}")
    print(f"\nLast close {res['last_date']:%a %b %d, %Y}: ${last:,.2f}")
    print(headline(res))
    print(f"Chance the price ends higher: {res['prob_up']:.0f}% "
          f"(simulated from past moves, separate from the models' forecast)\n")
    print(verdict(res))
    print(f"Up/down base rate in the test period: {res['test_up_share']:.0f}% of "
          f"{res['horizon']}-day periods went up\n")
    table = res["table"].copy()
    table.insert(0, "Forecast $", [fc.get(k, last) for k in table.index])
    print(table.round(2).to_string())

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 11), gridspec_kw={"height_ratios": [1, 1.1]})
    plot_forecast(res, a1); a1.set_title(headline(res), loc="left", fontsize=11, color=INK)
    plot_scores(res, a2); a2.set_title(verdict(res), loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nvidia_prediction.png")
    fig.savefig(out, dpi=130)
    print(f"\nChart saved to {out}")
