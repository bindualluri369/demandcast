"""DemandCast: demand forecast dashboard.

Run:  streamlit run app.py   (after python train.py)
"""
import joblib
import pandas as pd
import streamlit as st

from train import recursive_forecast

st.title("DemandCast: Demand Forecasting")


@st.cache_resource
def load():
    return joblib.load("model.joblib")


try:
    b = load()
except FileNotFoundError:
    st.error("model.joblib not found. Run `python train.py` first.")
    st.stop()

model, skus, sku_map, hist_df = b["model"], b["skus"], b["sku_map"], b["history"]
holidays = set(b["holidays"])

st.sidebar.header("Forecast settings")
sku = st.sidebar.selectbox("Product", skus)
horizon = st.sidebar.slider("Days to forecast", 7, 28, 14)
promo_on = st.sidebar.checkbox("Run a promotion during the forecast period")

s = hist_df[hist_df["sku"] == sku].sort_values("date")
last_date = s["date"].max()
dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)
promos = [int(promo_on)] * horizon
price = float(s["price"].iloc[-1])

pred = recursive_forecast(model, s["units"].values, dates, sku_map[sku], promos, price, holidays)

c1, c2, c3 = st.columns(3)
c1.metric("Forecast total", f"{pred.sum():,.0f} units")
c2.metric("Average per day", f"{pred.mean():,.1f}")
recent = s["units"].tail(horizon).mean()
c3.metric("Last period average", f"{recent:,.1f}", f"{pred.mean() - recent:+.1f} per day")

chart = pd.concat([
    pd.DataFrame({"Actual": s["units"].tail(60).values}, index=s["date"].tail(60)),
    pd.DataFrame({"Forecast": pred}, index=dates),
])
st.subheader(f"{sku}: last 60 days and next {horizon} days")
st.line_chart(chart)

with st.expander("Forecast table"):
    st.dataframe(pd.DataFrame({"date": dates.date, "forecast units": pred.round(0)}))

with st.expander("Model accuracy"):
    m = pd.DataFrame(b["metrics"]).T
    st.write("Rolling 14-day forecasts on the last 8 windows (lower is better):")
    st.dataframe(m.round(3))
    st.write("Most important features")
    st.bar_chart(b["importance"])
