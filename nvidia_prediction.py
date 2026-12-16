
"""
Install (all stable on Python 3.14 / Apple Silicon):
  pip install yfinance xgboost lightgbm scikit-learn statsmodels
              ta pandas numpy matplotlib seaborn scipy
"""

# ── stdlib ──────────────────────────────────────────────────────────────
import warnings, itertools, math, os
warnings.filterwarnings("ignore")

# ── safe numerics / plotting ────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from scipy.fft import fft
from scipy.signal import savgol_filter
from datetime import datetime, timedelta

# ── market data ─────────────────────────────────────────────────────────
import yfinance as yf

# ── technical indicators ────────────────────────────────────────────────
import ta

# ── time-series (pure Python / Fortran — no native extension crash) ─────
from statsmodels.tsa.arima.model import ARIMA   
from statsmodels.tsa.holtwinters import ExponentialSmoothing   # replaces Prophet
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ── sklearn (BLAS/LAPACK only — stable on 3.14) ─────────────────────────
from sklearn.preprocessing import MinMaxScaler, RobustScaler, QuantileTransformer
from sklearn.ensemble import (GradientBoostingRegressor, ExtraTreesRegressor,
                               RandomForestRegressor, HistGradientBoostingRegressor,
                               BaggingRegressor, AdaBoostRegressor)
from sklearn.linear_model import (BayesianRidge, HuberRegressor,
                                   ElasticNet, Ridge)
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor   # ← replaces PyTorch
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

# ── gradient boosters (have 3.14 wheels) ────────────────────────────────
import xgboost as xgb
import lightgbm as lgb

# ══════════════════════════════════════════════════════════════════════════
# COLOUR PALETTE + STYLE
# ══════════════════════════════════════════════════════════════════════════
plt.rcParams.update({
    'figure.facecolor': '#030308', 'axes.facecolor': '#09090f',
    'axes.edgecolor': '#1c1c36', 'axes.labelcolor': '#b0b0d0',
    'axes.titlecolor': '#ffffff', 'text.color': '#b0b0d0',
    'xtick.color': '#6666aa', 'ytick.color': '#6666aa',
    'grid.color': '#111124', 'grid.linestyle': '--', 'grid.alpha': 0.6,
    'font.family': 'monospace', 'legend.facecolor': '#09090f',
    'legend.edgecolor': '#2a2a55', 'legend.fontsize': 8,
})
NG='#00ff88'; NB='#00ccff'; NP='#cc55ff'; NO='#ff8800'
NK='#ff2266'; NY='#ffee00'; GOLD='#ffd700'; TEAL='#00ffcc'
LIME='#88ff44'; SALMON='#ff6677'; LILAC='#dd88ff'

CMAP = {
    'XGBoost': NG,   'LightGBM': LIME,  'HistGBM': NB,
    'GradBoost': NP, 'ExtraTrees': NO,   'RandomForest': TEAL,
    'SVR': NK,       'BayesRidge': LILAC,'HuberReg': GOLD,
    'MLP-Deep': NB,  'MLP-Wide': NP,     'MLP-Residual': LIME,
    'ARIMA': SALMON, 'HoltWinters': GOLD,'SARIMAX': NO,
    'KNN': '#ff99cc', 'Ensemble': NY
}

# ══════════════════════════════════════════════════════════════════════════
# 1 · DATA 
# ══════════════════════════════════════════════════════════════════════════
print("═"*70)
print("  NVIDIA (NVDA) — CRASH-FREE MULTI-MODEL PREDICTION ENGINE")
print("  Python 3.14 safe · no PyTorch · no CatBoost · no Prophet")
print("═"*70)
print("\n[1/9] Downloading NVDA historical data (6yr, 800+ rows)...")

end_dt   = datetime.today()
start_dt = end_dt - timedelta(days=6*365 + 60)   # buffer

raw = yf.download("NVDA", start=start_dt, end=end_dt, progress=False)
raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
raw.dropna(inplace=True)

if len(raw) < 800:
    # extend to 8 years
    start_dt = end_dt - timedelta(days=8*365)
    raw = yf.download("NVDA", start=start_dt, end=end_dt, progress=False)
    raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
    raw.dropna(inplace=True)

assert len(raw) >= 800, f"Got only {len(raw)} rows"
print(f"    ✓ {len(raw)} trading days  "
      f"({raw.index[0].date()} → {raw.index[-1].date()})")

# ══════════════════════════════════════════════════════════════════════════
# 2 · FEATURE ENGINEERING — 70+ INDICATORS
# ══════════════════════════════════════════════════════════════════════════
print("\n[2/9] Engineering 70+ features...")
df = raw.copy()

# Returns & log-returns
for p in [1, 2, 3, 5, 10, 20, 60]:
    df[f'ret{p}']    = df['Close'].pct_change(p)
    df[f'lret{p}']   = np.log(df['Close'] / df['Close'].shift(p))

# Moving averages + ratios
for w in [5, 10, 20, 50, 100, 200]:
    df[f'sma{w}']  = df['Close'].rolling(w).mean()
    df[f'ema{w}']  = df['Close'].ewm(span=w, adjust=False).mean()
    df[f'rsma{w}'] = df['Close'] / df[f'sma{w}']
    df[f'rema{w}'] = df['Close'] / df[f'ema{w}']

# Bollinger Bands (3 widths)
for dev in [1.5, 2.0, 2.5]:
    bb  = ta.volatility.BollingerBands(df['Close'], window=20, window_dev=dev)
    tag = str(dev).replace('.','')
    df[f'bb_up{tag}']  = bb.bollinger_hband()
    df[f'bb_lo{tag}']  = bb.bollinger_lband()
    df[f'bb_mid{tag}'] = bb.bollinger_mavg()
    df[f'bb_w{tag}']   = (df[f'bb_up{tag}']-df[f'bb_lo{tag}'])/df[f'bb_mid{tag}']
    df[f'bb_p{tag}']   = bb.bollinger_pband()

# RSI family
for w in [7, 14, 21, 28]:
    df[f'rsi{w}'] = ta.momentum.RSIIndicator(df['Close'], window=w).rsi()

# Stochastic
st = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close'])
df['stoch_k'] = st.stoch(); df['stoch_d'] = st.stoch_signal()

# MACD
mc = ta.trend.MACD(df['Close'])
df['macd'] = mc.macd(); df['macd_sig'] = mc.macd_signal(); df['macd_diff'] = mc.macd_diff()

# More momentum
df['cci']       = ta.trend.CCIIndicator(df['High'], df['Low'], df['Close']).cci()
df['williams']  = ta.momentum.WilliamsRIndicator(df['High'], df['Low'], df['Close']).williams_r()
df['roc']       = ta.momentum.ROCIndicator(df['Close'], window=10).roc()
df['tsi']       = ta.momentum.TSIIndicator(df['Close']).tsi()
df['mfi']       = ta.volume.MFIIndicator(df['High'], df['Low'], df['Close'], df['Volume']).money_flow_index()
df['ppo']       = ta.momentum.PercentagePriceOscillator(df['Close']).ppo()
df['kama']      = ta.momentum.KAMAIndicator(df['Close']).kama()

# Trend
adx = ta.trend.ADXIndicator(df['High'], df['Low'], df['Close'])
df['adx'] = adx.adx(); df['adx_p'] = adx.adx_pos(); df['adx_n'] = adx.adx_neg()
ar  = ta.trend.AroonIndicator(df['High'], df['Low'])
df['aroon_up'] = ar.aroon_up(); df['aroon_dn'] = ar.aroon_down()
df['aroon_osc']= df['aroon_up'] - df['aroon_dn']
ich = ta.trend.IchimokuIndicator(df['High'], df['Low'])
df['ich_a'] = ich.ichimoku_a(); df['ich_b'] = ich.ichimoku_b()
df['dpo']   = ta.trend.DPOIndicator(df['Close']).dpo()
df['trix']  = ta.trend.TRIXIndicator(df['Close']).trix()
df['mi']    = ta.trend.MassIndex(df['High'], df['Low']).mass_index()

# Volatility
df['atr']     = ta.volatility.AverageTrueRange(df['High'], df['Low'], df['Close']).average_true_range()
df['atr_pct'] = df['atr'] / df['Close']
df['ulcer']   = ta.volatility.UlcerIndex(df['Close']).ulcer_index()
dc = ta.volatility.DonchianChannel(df['High'], df['Low'], df['Close'])
df['dc_w'] = (dc.donchian_channel_hband() - dc.donchian_channel_lband()) / df['Close']
kc = ta.volatility.KeltnerChannel(df['High'], df['Low'], df['Close'])
df['kc_w'] = (kc.keltner_channel_hband() - kc.keltner_channel_lband()) / df['Close']
for w in [5, 10, 20, 60]:
    df[f'rvol{w}'] = df['ret1'].rolling(w).std() * np.sqrt(252)
df['vol_ratio'] = df['rvol5'] / df['rvol20']
df['vol_z20']   = (df['rvol5'] - df['rvol20']) / df['rvol20'].rolling(60).std()

# Volume
df['obv']       = ta.volume.OnBalanceVolumeIndicator(df['Close'], df['Volume']).on_balance_volume()
df['vwap']      = ((df['Volume']*(df['High']+df['Low']+df['Close'])/3).cumsum()
                   / df['Volume'].cumsum())
df['cmf']       = ta.volume.ChaikinMoneyFlowIndicator(df['High'], df['Low'], df['Close'], df['Volume']).chaikin_money_flow()
df['eom']       = ta.volume.EaseOfMovementIndicator(df['High'], df['Low'], df['Volume']).ease_of_movement()
df['vol_sma20'] = df['Volume'].rolling(20).mean()
df['vol_rat20'] = df['Volume'] / df['vol_sma20']
df['obv_sma20'] = df['obv'].rolling(20).mean()
df['obv_ratio'] = df['obv'] / df['obv_sma20'].replace(0, 1)

# Fourier harmonics
cv = df['Close'].values.astype(float)
fv = fft(cv)
for nc in [3, 8, 20, 50]:
    f2 = fv.copy(); f2[nc:-nc] = 0
    df[f'fft{nc}']  = np.real(np.fft.ifft(f2))
    df[f'fft{nc}d'] = df[f'fft{nc}'].diff()
    df[f'fft{nc}r'] = df['Close'] / df[f'fft{nc}'].replace(0, np.nan)

# Calendar / cyclical encoding
df['dow']     = df.index.dayofweek
df['month']   = df.index.month
df['quarter'] = df.index.quarter
df['doy']     = df.index.dayofyear
df['sin_wk']  = np.sin(2*np.pi*df['dow']/5)
df['cos_wk']  = np.cos(2*np.pi*df['dow']/5)
df['sin_yr']  = np.sin(2*np.pi*df['doy']/252)
df['cos_yr']  = np.cos(2*np.pi*df['doy']/252)
df['sin_mo']  = np.sin(2*np.pi*df['month']/12)
df['cos_mo']  = np.cos(2*np.pi*df['month']/12)
df['sin_q']   = np.sin(2*np.pi*df['quarter']/4)
df['cos_q']   = np.cos(2*np.pi*df['quarter']/4)

# Price structure / microstructure
df['hl_ratio']  = (df['High'] - df['Low']) / df['Close']
df['co_ratio']  = (df['Close'] - df['Open']) / df['Open']
df['gap']       = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)
df['shadow_up'] = (df['High'] - df[['Open','Close']].max(axis=1)) / df['Close']
df['shadow_dn'] = (df[['Open','Close']].min(axis=1) - df['Low'])  / df['Close']
df['body']      = abs(df['Close'] - df['Open']) / df['Close']

# Lagged closes (auto-regressive features)
for lag in [1, 2, 3, 5, 10]:
    df[f'lag_close{lag}'] = df['Close'].shift(lag)
    df[f'lag_ret{lag}']   = df['ret1'].shift(lag)

# Target: log-return over next FDAYS trading days
# Using log-returns instead of raw price avoids MinMaxScaler
# extrapolation when price is far outside the training range
FDAYS = 5
df['target'] = np.log(df['Close'].shift(-FDAYS) / df['Close'])
df.dropna(inplace=True)

FEAT_COLS = [c for c in df.columns
             if c not in ['Open','High','Low','Close','Volume',
                          'target','Adj Close','Dividends','Stock Splits']]
print(f"    ✓ {len(FEAT_COLS)} features  |  {len(df)} clean rows  (800+ ✓)")

# ══════════════════════════════════════════════════════════════════════════
# 3 · TRAIN / VAL / TEST
# ══════════════════════════════════════════════════════════════════════════
print("\n[3/9] Splitting data (68 / 16 / 16)...")
X = df[FEAT_COLS].values
y = df['target'].values        # log-returns

sp1 = int(len(X)*0.68)
sp2 = int(len(X)*0.84)

Xtr, ytr = X[:sp1],   y[:sp1]
Xva, yva = X[sp1:sp2],y[sp1:sp2]
Xte, yte = X[sp2:],   y[sp2:]

# Reference close prices — needed to convert log-return preds back to price
close_ref_te = df['Close'].values[sp2:sp2+len(yte)]
# Actual future prices (ground truth for evaluation)
yte_price = close_ref_te * np.exp(yte)

sx = RobustScaler()
# Log-returns are already small & centered — StandardScaler keeps them unit-variance
from sklearn.preprocessing import StandardScaler
sy_scl = StandardScaler()

Xtr_s = sx.fit_transform(Xtr)
Xva_s = sx.transform(Xva)
Xte_s = sx.transform(Xte)
ytr_s = sy_scl.fit_transform(ytr.reshape(-1,1)).ravel()
yva_s = sy_scl.transform(yva.reshape(-1,1)).ravel()
yte_s = sy_scl.transform(yte.reshape(-1,1)).ravel()

# Quantile-normalised version (helps MLP & SVR)
qt = QuantileTransformer(output_distribution='normal', random_state=42)
Xtr_q = qt.fit_transform(Xtr_s)
Xva_q = qt.transform(Xva_s)
Xte_q = qt.transform(Xte_s)

# Combined train+val for final-stage models
Xfull_s = np.vstack([Xtr_s, Xva_s])
yfull_s = np.concatenate([ytr_s, yva_s])
Xfull_q = np.vstack([Xtr_q, Xva_q])
yfull_q = np.concatenate([ytr_s, yva_s])

print(f"    ✓ Train:{sp1}  Val:{sp2-sp1}  Test:{len(X)-sp2}")

# ══════════════════════════════════════════════════════════════════════════
# 4 · TRAIN ALL MODELS
# ══════════════════════════════════════════════════════════════════════════
print("\n[4/9] Training 16 models...\n")
predictions = {}
metrics     = {}

def inv(scaled_arr):
    """Scaled log-return array → actual price array, anchored to test closes."""
    log_rets = sy_scl.inverse_transform(
        np.array(scaled_arr).reshape(-1, 1)).ravel()
    ref = close_ref_te[-len(log_rets):]
    return ref * np.exp(log_rets)

def evaluate(name, yt_price, yp_price):
    n = min(len(yt_price), len(yp_price))
    yt_price, yp_price = yt_price[-n:], yp_price[-n:]
    rmse = np.sqrt(mean_squared_error(yt_price, yp_price))
    mae  = mean_absolute_error(yt_price, yp_price)
    r2   = r2_score(yt_price, yp_price)
    mape = np.mean(np.abs((yt_price-yp_price)/(np.abs(yt_price)+1e-8)))*100
    metrics[name] = dict(RMSE=rmse, MAE=mae, R2=r2, MAPE=mape)
    mark = "✓" if r2>0.85 else ("~" if r2>0.60 else "✗")
    print(f"  {mark} {name:<22}  RMSE=${rmse:8.2f}  R²={r2:.4f}  MAPE={mape:.2f}%")

# ─── Gradient boosters ────────────────────────────────────────────────────
print("  ► XGBoost")
xgb_m = xgb.XGBRegressor(
    n_estimators=1500, learning_rate=0.015, max_depth=7,
    subsample=0.8, colsample_bytree=0.75, min_child_weight=3,
    reg_alpha=0.05, reg_lambda=1.2, gamma=0.1,
    early_stopping_rounds=50, random_state=42, verbosity=0)
xgb_m.fit(Xtr_s, ytr_s, eval_set=[(Xva_s, yva_s)], verbose=False)
p = inv(xgb_m.predict(Xte_s)); evaluate("XGBoost", yte_price, p); predictions['XGBoost'] = p

print("  ► LightGBM")
lgb_m = lgb.LGBMRegressor(
    n_estimators=1500, learning_rate=0.015, max_depth=8, num_leaves=63,
    subsample=0.8, colsample_bytree=0.75, reg_alpha=0.1, reg_lambda=1.0,
    min_child_samples=10, random_state=42, verbose=-1)
lgb_m.fit(Xtr_s, ytr_s, eval_set=[(Xva_s, yva_s)],
          callbacks=[lgb.early_stopping(50, verbose=False),
                     lgb.log_evaluation(period=-1)])
p = inv(lgb_m.predict(Xte_s)); evaluate("LightGBM", yte_price, p); predictions['LightGBM'] = p

print("  ► HistGradientBoosting (sklearn)")
hgb_m = HistGradientBoostingRegressor(
    max_iter=500, learning_rate=0.03, max_depth=7,
    min_samples_leaf=10, l2_regularization=0.1,
    early_stopping=True, validation_fraction=0.15, random_state=42)
hgb_m.fit(Xtr_s, ytr_s)
p = inv(hgb_m.predict(Xte_s)); evaluate("HistGBM", yte_price, p); predictions['HistGBM'] = p

print("  ► GradientBoosting")
gb_m = GradientBoostingRegressor(
    n_estimators=600, learning_rate=0.02, max_depth=5,
    subsample=0.8, min_samples_leaf=5, loss='huber', random_state=42)
gb_m.fit(Xtr_s, ytr_s)
p = inv(gb_m.predict(Xte_s)); evaluate("GradBoost", yte_price, p); predictions['GradBoost'] = p

print("  ► ExtraTrees")
et_m = ExtraTreesRegressor(n_estimators=400, max_depth=15, n_jobs=-1, random_state=42)
et_m.fit(Xtr_s, ytr_s)
p = inv(et_m.predict(Xte_s)); evaluate("ExtraTrees", yte_price, p); predictions['ExtraTrees'] = p

print("  ► RandomForest")
rf_m = RandomForestRegressor(n_estimators=300, max_depth=12, n_jobs=-1, random_state=42)
rf_m.fit(Xtr_s, ytr_s)
p = inv(rf_m.predict(Xte_s)); evaluate("RandomForest", yte_price, p); predictions['RandomForest'] = p

# ─── Kernel / linear ─────────────────────────────────────────────────────
print("  ► SVR (RBF kernel)")
svr_m = SVR(kernel='rbf', C=200, epsilon=0.005, gamma='scale')
svr_m.fit(Xtr_q, ytr_s)
p = inv(svr_m.predict(Xte_q)); evaluate("SVR", yte_price, p); predictions['SVR'] = p

print("  ► Bayesian Ridge")
br_m = BayesianRidge(max_iter=500)
br_m.fit(Xtr_q, ytr_s)
p = inv(br_m.predict(Xte_q)); evaluate("BayesRidge", yte_price, p); predictions['BayesRidge'] = p

print("  ► Huber Regression")
hub_m = HuberRegressor(epsilon=1.35, max_iter=500, alpha=0.001)
hub_m.fit(Xtr_q, ytr_s)
p = inv(hub_m.predict(Xte_q)); evaluate("HuberReg", yte_price, p); predictions['HuberReg'] = p

print("  ► K-Nearest Neighbours (k=7)")
knn_m = KNeighborsRegressor(n_neighbors=7, weights='distance', metric='minkowski', n_jobs=-1)
knn_m.fit(Xtr_s, ytr_s)
p = inv(knn_m.predict(Xte_s)); evaluate("KNN", yte_price, p); predictions['KNN'] = p

# ─── Neural networks via sklearn MLP ─────────────────────────────────────
print("  ► MLP Deep  (5-layer)")
mlp_deep = MLPRegressor(
    hidden_layer_sizes=(512, 256, 128, 64, 32),
    activation='relu', solver='adam', alpha=1e-4,
    learning_rate_init=5e-4, max_iter=300,
    early_stopping=True, validation_fraction=0.15,
    n_iter_no_change=20, random_state=42, verbose=False)
mlp_deep.fit(Xtr_q, ytr_s)
p = inv(mlp_deep.predict(Xte_q)); evaluate("MLP-Deep", yte_price, p); predictions['MLP-Deep'] = p

print("  ► MLP Wide  (3-layer wide)")
mlp_wide = MLPRegressor(
    hidden_layer_sizes=(1024, 512, 256),
    activation='tanh', solver='adam', alpha=1e-3,
    learning_rate_init=1e-3, max_iter=300,
    early_stopping=True, validation_fraction=0.15,
    n_iter_no_change=20, random_state=7, verbose=False)
mlp_wide.fit(Xtr_q, ytr_s)
p = inv(mlp_wide.predict(Xte_q)); evaluate("MLP-Wide", yte_price, p); predictions['MLP-Wide'] = p

print("  ► MLP Residual-style (6-layer)")
mlp_res = MLPRegressor(
    hidden_layer_sizes=(256, 512, 256, 128, 64, 32),
    activation='logistic', solver='adam', alpha=5e-4,
    learning_rate='adaptive', learning_rate_init=1e-3, max_iter=500,
    early_stopping=True, validation_fraction=0.15,
    n_iter_no_change=25, random_state=13, verbose=False)
mlp_res.fit(Xtr_q, ytr_s)
p = inv(mlp_res.predict(Xte_q)); evaluate("MLP-Residual", yte_price, p); predictions['MLP-Residual'] = p

# ─── Time-series on price levels ─────────────────────────────────────────
close_tr = df['Close'].values[:sp1]

print("  ► ARIMA (auto grid)")
best_aic, best_arima, best_order = np.inf, None, (2,1,2)
for pp, d, q in itertools.product([1,2,3], [0,1], [1,2,3]):
    try:
        m = ARIMA(close_tr, order=(pp,d,q)).fit()
        if m.aic < best_aic:
            best_aic, best_order, best_arima = m.aic, (pp,d,q), m
    except Exception:
        pass
arima_fc   = best_arima.forecast(steps=len(yte)+FDAYS)
arima_pred = arima_fc[:len(yte)]
evaluate("ARIMA", yte_price, arima_pred); predictions['ARIMA'] = arima_pred

print("  ► Holt-Winters ETS")
try:
    hw_model  = ExponentialSmoothing(close_tr, trend='add', damped_trend=True,
                                      seasonal='add', seasonal_periods=60,
                                      initialization_method='heuristic')
    hw_fit    = hw_model.fit(optimized=True, use_brute=True)
except Exception:
    hw_model  = ExponentialSmoothing(close_tr, trend='add', damped_trend=True)
    hw_fit    = hw_model.fit()
hw_fc_all = hw_fit.forecast(len(yte)+FDAYS)
hw_pred   = hw_fc_all[:len(yte)]
hw_future = hw_fc_all[len(yte):len(yte)+FDAYS]
evaluate("HoltWinters", yte_price, hw_pred); predictions['HoltWinters'] = hw_pred

print("  ► SARIMAX")
try:
    sarimax_m    = SARIMAX(close_tr, order=(2,1,2),
                            seasonal_order=(1,1,1,5)).fit(disp=False)
    sarimax_fc   = sarimax_m.forecast(steps=len(yte)+FDAYS)
    sarimax_pred = sarimax_fc[:len(yte)]
    evaluate("SARIMAX", yte_price, sarimax_pred)
    predictions['SARIMAX'] = sarimax_pred
except Exception as e:
    print(f"  ~ SARIMAX skipped: {e}")

# ══════════════════════════════════════════════════════════════════════════
# 5 · WEIGHTED ENSEMBLE
# ══════════════════════════════════════════════════════════════════════════
print("\n[5/9] Building weighted ensemble (inverse-RMSE weights)...")
min_len = min(len(v) for v in predictions.values())
aligned = {k: v[-min_len:] for k, v in predictions.items()}
yte_a   = yte_price[-min_len:]

inv_w    = {k: 1.0/max(metrics[k]['RMSE'], 0.01) for k in aligned}
tot      = sum(inv_w.values())
w        = {k: v/tot for k, v in inv_w.items()}
ens_pred = sum(w[k]*aligned[k] for k in aligned)
evaluate("Ensemble", yte_a, ens_pred)
predictions['Ensemble'] = ens_pred

# ══════════════════════════════════════════════════════════════════════════
# 6 · 1-WEEK FORECAST
# ══════════════════════════════════════════════════════════════════════════
print("\n[6/9] Generating 1-week forecasts...")
last_close = float(df['Close'].values[-1])
last_date  = df.index[-1]

def next_biz(start, n):
    days, d = [], start
    while len(days) < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            days.append(d)
    return days

fut_dates = next_biz(last_date, FDAYS)
lr_s = sx.transform(df[FEAT_COLS].values[-1:])
lr_q = qt.transform(lr_s)

def fcast_sk(model, X):
    """Predict log-return → multiply by last close to get next-week price."""
    raw     = np.array(model.predict(X)).reshape(-1, 1)
    log_ret = sy_scl.inverse_transform(raw).ravel()[0]
    return last_close * np.exp(log_ret)

fw = {
    'XGBoost':      fcast_sk(xgb_m,  lr_s),
    'LightGBM':     fcast_sk(lgb_m,  lr_s),
    'HistGBM':      fcast_sk(hgb_m,  lr_s),
    'GradBoost':    fcast_sk(gb_m,   lr_s),
    'ExtraTrees':   fcast_sk(et_m,   lr_s),
    'RandomForest': fcast_sk(rf_m,   lr_s),
    'SVR':          fcast_sk(svr_m,  lr_q),
    'BayesRidge':   fcast_sk(br_m,   lr_q),
    'HuberReg':     fcast_sk(hub_m,  lr_q),
    'KNN':          fcast_sk(knn_m,  lr_s),
    'MLP-Deep':     fcast_sk(mlp_deep,  lr_q),
    'MLP-Wide':     fcast_sk(mlp_wide,  lr_q),
    'MLP-Residual': fcast_sk(mlp_res,   lr_q),
    'ARIMA':        float(best_arima.forecast(steps=FDAYS)[-1]),
    'HoltWinters':  float(hw_future[-1]),
}
if 'SARIMAX' in predictions:
    fw['SARIMAX'] = float(sarimax_m.forecast(steps=FDAYS)[-1])

fw['Ensemble'] = float(np.mean(list(fw.values())))

print(f"\n  Last close  : ${last_close:.2f}  ({last_date.strftime('%b %d, %Y')})")
print(f"  Forecast to : {fut_dates[-1].strftime('%A, %b %d, %Y')}\n")
for name, val in sorted(fw.items(), key=lambda x: x[1], reverse=True):
    chg = (val-last_close)/last_close*100
    bar = ('▲' if chg>0 else '▼') + '█'*min(int(abs(chg)*3), 40)
    print(f"  {name:<16}  ${val:8.2f}  {chg:+6.2f}%  {bar}")

# ══════════════════════════════════════════════════════════════════════════
# 7 · MONTE CARLO — 20,000 PATHS (GBM + JUMP DIFFUSION)
# ══════════════════════════════════════════════════════════════════════════
print("\n[7/9] Monte Carlo Jump-Diffusion (20,000 paths)...")
log_r = df['lret1'].dropna()
mu    = log_r.mean()
sig   = log_r.std()
N_SIM = 20_000
np.random.seed(42)

# Merton jump parameters estimated from data
big_moves = log_r[abs(log_r) > 2*sig]
lam   = len(big_moves) / len(log_r) * 252   # jumps/yr
mu_j  = float(big_moves.mean()) if len(big_moves) else 0.0
sig_j = float(big_moves.std())  if len(big_moves) > 1 else sig*0.5

mc     = np.zeros((N_SIM, FDAYS+1))
mc[:,0]= last_close
for d in range(1, FDAYS+1):
    z    = np.random.normal(0, 1, N_SIM)
    n_j  = np.random.poisson(lam/252, N_SIM)
    jump = np.array([
        np.random.normal(mu_j, sig_j, max(nj,1))[:nj].sum() if nj>0 else 0.0
        for nj in n_j
    ])
    mc[:,d] = mc[:,d-1] * np.exp((mu - 0.5*sig**2) + sig*z + jump)

mc_fin = mc[:,-1]
mc_p5, mc_p25, mc_p50, mc_p75, mc_p95 = [np.percentile(mc_fin, p) for p in [5,25,50,75,95]]
prob_up = (mc_fin > last_close).mean() * 100
var_95  = last_close - mc_p5

print(f"    Median  : ${mc_p50:.2f}  ({(mc_p50-last_close)/last_close*100:+.2f}%)")
print(f"    Bull 95%: ${mc_p95:.2f}  Bear 5%: ${mc_p5:.2f}")
print(f"    P(↑)    : {prob_up:.1f}%    VaR(95%): -${var_95:.2f}")

# ══════════════════════════════════════════════════════════════════════════
# 8 · MEGA DASHBOARD — 12 PANELS
# ══════════════════════════════════════════════════════════════════════════
print("\n[8/9] Rendering 12-panel dashboard...")

fig = plt.figure(figsize=(28, 38))
fig.patch.set_facecolor('#020208')
gs = gridspec.GridSpec(6, 3, figure=fig,
                        hspace=0.50, wspace=0.32,
                        top=0.956, bottom=0.03, left=0.055, right=0.975)

fig.text(0.5, 0.977,
         '⚡  N V I D I A (NVDA) — AI PRICE PREDICTION DASHBOARD  ⚡',
         ha='center', fontsize=19, color='white',
         fontweight='bold', fontfamily='monospace')
fig.text(0.5, 0.962,
         f'16 Models  ·  70+ Features  ·  {N_SIM:,}-path MC Jump-Diffusion  '
         f'·  Generated {datetime.today().strftime("%B %d, %Y")}',
         ha='center', fontsize=10.5, color=NB, fontfamily='monospace')

HIST = 300

# ── P1: Price + all model test predictions + forecast cone ────────────────
ax1 = fig.add_subplot(gs[0, :])
dte  = df.index[-HIST:]
ax1.fill_between(dte, df['bb_lo20'].values[-HIST:], df['bb_up20'].values[-HIST:],
                 color=NB, alpha=0.07, label='BB(2σ)')
ax1.plot(dte, df['Close'].values[-HIST:], color='white', lw=1.8, label='NVDA Close', zorder=6)
ax1.plot(dte, df['sma50'].values[-HIST:],  color=NG, lw=0.9, alpha=0.7, ls='--', label='SMA50')
ax1.plot(dte, df['sma200'].values[-HIST:], color=NO, lw=0.9, alpha=0.7, ls='--', label='SMA200')

dates_te = df.index[-min_len:]
for name, pred in aligned.items():
    ax1.plot(dates_te, pred,
             color=CMAP.get(name, '#777799'), lw=0.5, alpha=0.25)
ax1.plot(dates_te, ens_pred, color=NY, lw=2.2, ls='--', label='Ensemble (test)', zorder=7)

# Forecast cone
fx = [last_date] + fut_dates
ens_target = fw['Ensemble']
ax1.fill_between(fx,
                 np.linspace(last_close, mc_p5,  FDAYS+1),
                 np.linspace(last_close, mc_p95, FDAYS+1),
                 color=NY, alpha=0.10, label='MC 5-95 cone')
ax1.fill_between(fx,
                 np.linspace(last_close, mc_p25, FDAYS+1),
                 np.linspace(last_close, mc_p75, FDAYS+1),
                 color=NY, alpha=0.20)
ax1.plot(fx, np.linspace(last_close, ens_target, FDAYS+1),
         color=NY, lw=3.0, label=f'Ensemble Forecast ${ens_target:.2f}', zorder=8)
ax1.axvline(last_date, color=NY, lw=1.2, ls=':', alpha=0.8)
ax1.scatter(fut_dates[-1], ens_target, s=180, color=NY,
            edgecolors='white', lw=2, zorder=9)
ax1.set_title('Price History · Test-Set Model Predictions · 1-Week Forecast',
              color='white', fontsize=13, pad=8)
ax1.set_ylabel('Price (USD)', color=NG)
ax1.legend(ncol=5, fontsize=7.5, loc='upper left')
ax1.set_facecolor('#07070f'); ax1.grid(True, alpha=0.25)
for s in ax1.spines.values(): s.set_edgecolor('#1a1a3a')

# ── P2: RMSE comparison ───────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
names  = [k for k in sorted(metrics, key=lambda x: metrics[x]['RMSE'])]
rmses  = [metrics[k]['RMSE'] for k in names]
cols2  = [CMAP.get(k, '#888899') for k in names]
bars2  = ax2.barh(names, rmses, color=cols2, edgecolor='#00000f', height=0.72)
for b, v in zip(bars2, rmses):
    ax2.text(v+0.1, b.get_y()+b.get_height()/2,
             f'${v:.1f}', va='center', fontsize=7.5, color='white')
ax2.set_title('RMSE — sorted best → worst', color='white', fontsize=10)
ax2.invert_xaxis()
ax2.set_facecolor('#07070f'); ax2.grid(True, alpha=0.25, axis='x')

# ── P3: R² bars ───────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
r2s   = [metrics[k]['R2'] for k in names]
cols3 = [CMAP.get(k, '#888899') for k in names]
b3    = ax3.bar(range(len(names)), r2s, color=cols3, edgecolor='#00000f', width=0.72)
for i, (v, n) in enumerate(zip(r2s, names)):
    ax3.text(i, v+0.003, f'{v:.3f}', ha='center',
             fontsize=6.5, color='white', rotation=50)
ax3.axhline(1, color=NG, lw=0.8, ls='--', alpha=0.4)
ax3.set_title('R² Score', color='white', fontsize=10)
ax3.set_xticks(range(len(names)))
ax3.set_xticklabels(names, rotation=50, ha='right', fontsize=7)
ax3.set_facecolor('#07070f'); ax3.grid(True, alpha=0.25, axis='y')

# ── P4: 1-week forecast bar ────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
fw_n = list(fw.keys()); fw_v = list(fw.values())
fc4  = [NG if v>last_close else NK for v in fw_v]
ax4.barh(fw_n, fw_v, color=fc4, edgecolor='#00000f', height=0.72)
ax4.axvline(last_close, color='white', lw=1.5, ls='--', alpha=0.9)
for i, (n, v) in enumerate(zip(fw_n, fw_v)):
    chg = (v-last_close)/last_close*100
    ax4.text(max(v, last_close)+0.2, i,
             f'${v:.1f} ({chg:+.1f}%)', va='center', fontsize=7.5, color='white')
ax4.set_title(f'1-Week Forecast  [now=${last_close:.2f}]', color='white', fontsize=10)
ax4.set_facecolor('#07070f'); ax4.grid(True, alpha=0.25, axis='x')

# ── P5: MC distribution ────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, :2])
ax5.hist(mc_fin, bins=140, density=True, color=NB, alpha=0.45, edgecolor='none')
kde = stats.gaussian_kde(mc_fin)
kx  = np.linspace(mc_fin.min(), mc_fin.max(), 600)
ax5.plot(kx, kde(kx), color=NG, lw=2.5)
ax5.fill_between(kx, kde(kx), where=(kx>mc_p5)&(kx<mc_p95),
                 color=NB, alpha=0.2, label='5–95th %ile')
ax5.fill_between(kx, kde(kx), where=(kx>mc_p25)&(kx<mc_p75),
                 color=NB, alpha=0.3, label='IQR')
for val, col, lbl in [
    (last_close, 'white',  f'Now  ${last_close:.2f}'),
    (mc_p50,     NY,       f'Med  ${mc_p50:.2f}'),
    (mc_p95,     NG,       f'Bull ${mc_p95:.2f}'),
    (mc_p5,      NK,       f'Bear ${mc_p5:.2f}'),
    (ens_target, GOLD,     f'Ens  ${ens_target:.2f}'),
]:
    ax5.axvline(val, color=col, lw=2.0, label=lbl)
ax5.set_title(f'Monte Carlo Jump-Diffusion ({N_SIM:,} paths) — Final Price Distribution',
              color='white', fontsize=12)
ax5.set_xlabel('Price (USD)', color=NG)
ax5.set_ylabel('Density', color=NG)
ax5.legend(ncol=3, fontsize=8.5)
ax5.set_facecolor('#07070f'); ax5.grid(True, alpha=0.25)

# ── P6: MC path fan ────────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 2])
dx = list(range(FDAYS+1))
sel_paths = mc[np.random.choice(N_SIM, 600, replace=False)]
for path in sel_paths:
    ax6.plot(dx, path, alpha=0.035, lw=0.8, color=NB)
for pct, col, lbl in [(5,NK,'5%'),(25,NO,'25th'),(50,NY,'Median'),(75,NG,'75th'),(95,TEAL,'95%')]:
    ax6.plot(dx, np.percentile(mc, pct, axis=0), color=col, lw=2.2, label=lbl)
ax6.fill_between(dx, np.percentile(mc,5,0), np.percentile(mc,95,0),
                 color=NB, alpha=0.12)
ax6.scatter(0, last_close, color='white', s=100, zorder=9)
ax6.set_title('MC Sample Paths (600 shown)', color='white', fontsize=10)
ax6.set_xticks(dx)
ax6.set_xticklabels(['Now']+[d.strftime('%a') for d in fut_dates], fontsize=8)
ax6.legend(fontsize=8)
ax6.set_facecolor('#07070f'); ax6.grid(True, alpha=0.25)

# ── P7: RSI ────────────────────────────────────────────────────────────────
R = 200
ax7 = fig.add_subplot(gs[3, 0])
ax7.plot(df.index[-R:], df['rsi14'].values[-R:], color=NP, lw=1.5, label='RSI14')
ax7.plot(df.index[-R:], df['rsi7'].values[-R:],  color=NB, lw=1.0, alpha=0.7, label='RSI7')
ax7.axhline(70, color=NK, lw=1, ls='--'); ax7.axhline(30, color=NG, lw=1, ls='--')
ax7.axhline(50, color='grey', lw=0.7, alpha=0.4)
ax7.fill_between(df.index[-R:], df['rsi14'].values[-R:], 70,
                 where=df['rsi14'].values[-R:]>=70, color=NK, alpha=0.2)
ax7.fill_between(df.index[-R:], df['rsi14'].values[-R:], 30,
                 where=df['rsi14'].values[-R:]<=30, color=NG, alpha=0.2)
ax7.set_ylim(0,100); ax7.set_title('RSI (7 / 14)', color='white', fontsize=10)
ax7.set_facecolor('#07070f'); ax7.grid(True, alpha=0.25); ax7.legend(fontsize=8)

# ── P8: MACD ───────────────────────────────────────────────────────────────
ax8 = fig.add_subplot(gs[3, 1])
ax8.plot(df.index[-R:], df['macd'].values[-R:],     color=NB, lw=1.5, label='MACD')
ax8.plot(df.index[-R:], df['macd_sig'].values[-R:], color=NO, lw=1.5, label='Signal')
diffs = df['macd_diff'].values[-R:]
ax8.bar(df.index[-R:], diffs,
        color=[NG if v>0 else NK for v in diffs], alpha=0.6, width=0.9)
ax8.axhline(0, color='white', lw=0.7, alpha=0.4)
ax8.set_title('MACD', color='white', fontsize=10)
ax8.legend(fontsize=8); ax8.set_facecolor('#07070f'); ax8.grid(True, alpha=0.25)

# ── P9: Volume ─────────────────────────────────────────────────────────────
ax9 = fig.add_subplot(gs[3, 2])
vcols = [NG if r>0 else NK for r in df['ret1'].values[-R:]]
ax9.bar(df.index[-R:], df['Volume'].values[-R:]/1e6, color=vcols, alpha=0.7, width=0.9)
ax9.plot(df.index[-R:], df['vol_sma20'].values[-R:]/1e6,
         color='white', lw=1.5, label='20d avg')
ax9.set_title('Volume (M shares)', color='white', fontsize=10)
ax9.set_ylabel('Millions', color=NG, fontsize=9)
ax9.legend(fontsize=8); ax9.set_facecolor('#07070f'); ax9.grid(True, alpha=0.25)

# ── P10: Volatility surface ────────────────────────────────────────────────
ax10 = fig.add_subplot(gs[4, :2])
vol_cols = [NG, NB, NP, NO]
for w, c in zip([5, 10, 20, 60], vol_cols):
    ax10.plot(df.index[-R:], df[f'rvol{w}'].values[-R:]*100,
              color=c, lw=1.3, label=f'{w}d Vol')
ax10.fill_between(df.index[-R:],
                  df['rvol5'].values[-R:]*100, df['rvol60'].values[-R:]*100,
                  where=df['rvol5'].values[-R:]>df['rvol60'].values[-R:],
                  color=NK, alpha=0.15, label='Vol spike zone')
ax10.set_title('Realized Volatility — Multi-Window (%)', color='white', fontsize=11)
ax10.set_ylabel('Annualised Vol (%)', color=NG)
ax10.legend(ncol=5, fontsize=8.5)
ax10.set_facecolor('#07070f'); ax10.grid(True, alpha=0.25)

# ── P11: Feature importance (XGB + LGB avg) ───────────────────────────────
ax11 = fig.add_subplot(gs[4, 2])
fi_xgb = pd.Series(xgb_m.feature_importances_, index=FEAT_COLS)
fi_lgb = pd.Series(lgb_m.feature_importances_, index=FEAT_COLS)
fi_avg = (fi_xgb/fi_xgb.sum() + fi_lgb/fi_lgb.sum()).nlargest(18)
bar_cols = plt.cm.plasma(np.linspace(0.15, 0.92, len(fi_avg)))
ax11.barh(fi_avg.index[::-1], fi_avg.values[::-1],
          color=bar_cols[::-1], edgecolor='none')
ax11.set_title('Top 18 Features\n(XGB + LGB avg importance)', color='white', fontsize=10)
ax11.set_facecolor('#07070f'); ax11.grid(True, alpha=0.25, axis='x')
ax11.tick_params(axis='y', labelsize=7.5)

# ── P12: Summary card ──────────────────────────────────────────────────────
ax12 = fig.add_subplot(gs[5, :])
ax12.set_facecolor('#04040c'); ax12.axis('off')
ax12.set_xlim(0, 1); ax12.set_ylim(0, 1)

# Neon border
rect = FancyBboxPatch((0.01, 0.04), 0.98, 0.92,
                       boxstyle="round,pad=0.01",
                       fill=False, edgecolor=NB, linewidth=2.0)
ax12.add_patch(rect)

chg_ens = (ens_target-last_close)/last_close*100
signal  = "BULLISH 🚀" if chg_ens>1 else ("BEARISH 🔻" if chg_ens<-1 else "NEUTRAL ⚖")
sig_col = NG if chg_ens>1 else (NK if chg_ens<-1 else NY)
best_m  = min(metrics, key=lambda k: metrics[k]['RMSE'])

# Left stats
left_info = [
    ("TICKER",          "NVIDIA — NVDA",                         GOLD),
    ("LAST CLOSE",      f"${last_close:.2f}",                    NG),
    ("FORECAST DATE",   fut_dates[-1].strftime('%A, %b %d %Y'), NB),
    ("ENSEMBLE FCAST",  f"${ens_target:.2f}",                    NY),
    ("EXPECTED CHANGE", f"{chg_ens:+.2f}%",                      sig_col),
    ("SIGNAL",          signal,                                   sig_col),
    ("MC BULL 95th",    f"${mc_p95:.2f}",                        NG),
    ("MC BEAR  5th",    f"${mc_p5:.2f}",                         NK),
    ("MC MEDIAN",       f"${mc_p50:.2f}",                        NY),
    ("P(PRICE ↑)",      f"{prob_up:.1f}%",                       NB),
    ("VaR 95%",         f"-${var_95:.2f}",                       SALMON),
]
for i, (lbl, val, col) in enumerate(left_info):
    y = 0.90 - i*0.080
    ax12.text(0.03, y, lbl+':', color='#7777aa', fontsize=9,
              fontfamily='monospace', va='center')
    ax12.text(0.25, y, val, color=col, fontsize=10,
              fontfamily='monospace', va='center', fontweight='bold')

# Separator
ax12.axvline(0.50, ymin=0.06, ymax=0.94, color='#222244', linewidth=1.2)

# Right scorecard
rx = 0.52
ax12.text(rx+0.14, 0.90, 'MODEL SCORECARD (sorted by RMSE)',
          color=GOLD, fontsize=10, fontweight='bold',
          fontfamily='monospace', ha='center')
headers = ['MODEL', 'RMSE', 'MAE', 'R²', 'MAPE', '1WK FCAST']
cxs     = [rx, rx+0.075, rx+0.138, rx+0.196, rx+0.255, rx+0.315]
for j, h in enumerate(headers):
    ax12.text(cxs[j], 0.83, h, color=NB, fontsize=7.5,
              fontfamily='monospace', fontweight='bold')

sorted_models = sorted(metrics, key=lambda k: metrics[k]['RMSE'])
for i, name in enumerate(sorted_models):
    y = 0.79 - i*0.056
    if y < 0.07: break
    rc = NG if metrics[name]['R2']>0.90 else (NY if metrics[name]['R2']>0.80 else 'white')
    fv = fw.get(name)
    fs = f"${fv:.2f}" if fv else "—"
    row = [name,
           f"${metrics[name]['RMSE']:.2f}",
           f"${metrics[name]['MAE']:.2f}",
           f"{metrics[name]['R2']:.3f}",
           f"{metrics[name]['MAPE']:.1f}%",
           fs]
    for j, v in enumerate(row):
        ax12.text(cxs[j], y, v, color=rc, fontsize=7.5, fontfamily='monospace')

ax12.text(0.5, 0.055,
          '⚠  FOR EDUCATIONAL / RESEARCH PURPOSES ONLY — NOT FINANCIAL ADVICE  ⚠',
          ha='center', color='#444466', fontsize=8, fontfamily='monospace')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PNG    = os.path.join(SCRIPT_DIR, 'nvidia_prediction.png')
plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight',
            facecolor='#020208', edgecolor='none')
print(f"    ✓ Saved → {OUT_PNG}")
plt.show()

# ══════════════════════════════════════════════════════════════════════════
# FINAL PRINT
# ══════════════════════════════════════════════════════════════════════════
print("\n[9/9] Done.\n")
print("═"*70)
print("  FINAL SUMMARY")
print("═"*70)
print(f"  Rows used    : {len(df)}")
print(f"  Features     : {len(FEAT_COLS)}")
print(f"  Models       : {len(metrics)}")
print()
print(f"  Last Close   : ${last_close:.2f}")
print(f"  Ensemble     : ${ens_target:.2f}  ({chg_ens:+.2f}%)  ← {signal}")
print(f"  Bull 95%     : ${mc_p95:.2f}")
print(f"  Bear  5%     : ${mc_p5:.2f}")
print(f"  P(↑ next wk) : {prob_up:.1f}%")
print(f"  VaR (95%)    : -${var_95:.2f}")
print()
print(f"  Best model   : {best_m}")
print(f"    RMSE       : ${metrics[best_m]['RMSE']:.2f}")
print(f"    R²         : {metrics[best_m]['R2']:.4f}")
print(f"    MAPE       : {metrics[best_m]['MAPE']:.2f}%")
print("═"*70)
