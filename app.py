"""Web page for the forecast. Start it with:  streamlit run app.py"""

import matplotlib.pyplot as plt
import streamlit as st

from nvidia_prediction import run, last_completed_day, plot_forecast, plot_scores, headline, verdict

st.set_page_config(page_title="Stock forecast", layout="centered")

with st.sidebar:
    ticker = st.text_input("Ticker", "NVDA").strip().upper()
    horizon = st.slider("Trading days ahead", 1, 20, 5)
    n_sim = st.select_slider("Monte Carlo paths", [2_000, 5_000, 20_000, 50_000], 20_000)


# Cache results per settings and trading day: changing back to earlier settings is instant,
# and the models retrain once a new trading day has closed.
@st.cache_data(show_spinner=False)
def forecast(ticker, horizon, n_sim, day):
    return run(ticker, horizon, n_sim, log=lambda msg: None)


day = last_completed_day()
with st.spinner(f"Training 16 models on {ticker}, about 30 seconds..."):
    try:
        res = forecast(ticker, horizon, n_sim, day)
    except ValueError as e:
        st.error(str(e))
        st.stop()

if res["warning"]:
    st.warning(res["warning"])
    forecast.clear(ticker, horizon, n_sim, day)       # don't keep it: Yahoo may fill the gap soon

last, ens = res["last_close"], res["forecasts"]["Ensemble"]
st.subheader(headline(res))

c1, c2, c3 = st.columns(3)
c1.metric(f"Close {res['last_date']:%b %d}", f"${last:,.2f}")
c2.metric("Models' forecast", f"${ens:,.2f}", f"{(ens - last) / last * 100:+.1f}%")
c3.metric("Chance it ends higher", f"{res['prob_up']:.0f}%")
st.caption("The chance comes from simulating the stock's past moves, not from the models, "
           "so the two can point in different directions.")
st.pyplot(plot_forecast(res))
st.caption("Shaded: where 50% and 90% of simulated price paths end. Green line: the models' ensemble forecast.")

st.subheader(verdict(res))
st.pyplot(plot_scores(res))
st.caption(f"Each model's average error on the test period, compared with guessing the price stays the same. "
           f"For 'Up/down right', compare with always guessing up: that was right {res['test_up_share']:.0f}% "
           f"of the time in the test period.")

with st.expander("All scores and forecasts"):
    table = res["table"].copy()
    table.insert(0, "Forecast $", [res["forecasts"].get(k, last) for k in table.index])
    st.dataframe(table.round(2), width="stretch")

st.caption("A learning project, not financial advice.")

plt.close("all")                                      # free the chart memory after each rerun
