"""DemandCast (basic + intermediate): forecast daily product demand.

Run:  python train.py
- Baselines: seasonal naive (same weekday last week) and 7-day moving average
- Model: XGBoost with lag, rolling, calendar, promotion and holiday features
- Evaluation: WMAPE, MAE, RMSE on a recursive 14-day forecast, repeated over
  8 rolling windows at the end of the data
Uses sales.csv (columns: date, sku, units, promo, price) if present,
otherwise generates synthetic data.
"""
import os

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

HORIZON = 14
N_WINDOWS = 8
LAGS = [1, 7, 14, 28]
FEATURES = ["sku_code", "dow", "month", "is_holiday", "promo", "price",
            "lag_1", "lag_7", "lag_14", "lag_28", "roll_7", "roll_28"]
HOLIDAYS = ["2024-01-14", "2024-03-25", "2024-08-15", "2024-10-31", "2024-11-12", "2024-12-25",
            "2025-01-14", "2025-03-14", "2025-08-15", "2025-10-20", "2025-11-01", "2025-12-25",
            "2026-01-14", "2026-03-04", "2026-08-15", "2026-11-08", "2026-12-25",
            "2027-01-14", "2027-03-22", "2027-08-15"]


def make_synthetic(seed=11):
    """Step 1: 5 products x about 3 years of daily sales with weekly/yearly patterns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", "2026-11-30")
    holidays = pd.to_datetime(HOLIDAYS)
    rows = []
    for i, sku in enumerate(["Rice 5kg", "Shampoo", "Biscuits", "Detergent", "Cooking Oil"]):
        base = rng.uniform(40, 120)
        trend = np.linspace(0, rng.uniform(0.1, 0.4), len(dates))
        weekly = np.array([0.9, 0.9, 0.95, 1.0, 1.1, 1.3, 1.25])[dates.dayofweek]
        yearly = 1 + 0.15 * np.sin(2 * np.pi * (dates.dayofyear - 60) / 365 + i)
        holiday = dates.isin(holidays).astype(int)
        promo = (rng.random(len(dates)) < 0.08).astype(int)
        price = np.round(rng.uniform(20, 200) * (1 - 0.15 * promo), 2)
        mean = base * (1 + trend) * weekly * yearly * (1 + 0.35 * holiday) * (1 + 0.4 * promo)
        units = np.maximum(0, rng.normal(mean, mean * 0.08)).round()
        rows.append(pd.DataFrame({"date": dates, "sku": sku, "units": units,
                                  "promo": promo, "price": price, "is_holiday": holiday}))
    return pd.concat(rows, ignore_index=True)


def add_calendar(df):
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    return df


def build_features(df):
    """Step 2: lag and rolling features, computed per product."""
    df = df.sort_values(["sku", "date"]).copy()
    g = df.groupby("sku")["units"]
    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    df["roll_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["roll_28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
    return df


def row_features(hist_units, d, sku_code, promo, price, is_holiday):
    """Features for one future day, from the history list (actuals + earlier predictions)."""
    s = pd.Series(hist_units)
    return [sku_code, d.dayofweek, d.month, is_holiday, promo, price,
            s.iloc[-1], s.iloc[-7], s.iloc[-14], s.iloc[-28],
            s.iloc[-7:].mean(), s.iloc[-28:].mean()]


def recursive_forecast(model, hist_units, dates, sku_code, promos, price, holidays):
    """Step 4: predict one day, feed the prediction back in as the next lag."""
    hist = list(hist_units)
    out = []
    for d, p in zip(dates, promos):
        x = pd.DataFrame([row_features(hist, d, sku_code, p, price, int(d in holidays))],
                         columns=FEATURES)
        y = max(0.0, float(model.predict(x)[0]))
        out.append(y)
        hist.append(y)
    return np.array(out)


def wmape(actual, pred):
    return float(np.abs(actual - pred).sum() / actual.sum())


def main():
    if os.path.exists("sales.csv"):
        print("Using sales.csv")
        df = pd.read_csv("sales.csv", parse_dates=["date"])
        if "is_holiday" not in df.columns:
            df["is_holiday"] = df["date"].isin(pd.to_datetime(HOLIDAYS)).astype(int)
        source = "csv"
    else:
        print("sales.csv not found, using synthetic data")
        df = make_synthetic()
        source = "synthetic"

    df = add_calendar(df)
    skus = sorted(df["sku"].unique())
    sku_map = {s: i for i, s in enumerate(skus)}
    df["sku_code"] = df["sku"].map(sku_map)
    feat = build_features(df).dropna()

    last_date = df["date"].max()
    test_start = last_date - pd.Timedelta(days=HORIZON * N_WINDOWS - 1)
    train = feat[feat["date"] < test_start]
    print(f"Products: {len(skus)}, days: {df['date'].nunique()}, training rows: {len(train)}")

    # Step 3: XGBoost on the engineered features
    model = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                         subsample=0.9, n_jobs=-1, random_state=42)
    model.fit(train[FEATURES], train["units"])

    # Rolling-window evaluation: forecast 14 days, compare with actuals, repeat
    holidays = set(pd.to_datetime(HOLIDAYS))
    errs = {"XGBoost": [], "Seasonal naive": [], "7-day average": []}
    actuals = []
    for w in range(N_WINDOWS):
        start = test_start + pd.Timedelta(days=HORIZON * w)
        dates = pd.date_range(start, periods=HORIZON)
        for sku in skus:
            s = df[df["sku"] == sku].set_index("date")
            hist = s.loc[: start - pd.Timedelta(days=1), "units"].values
            fut = s.loc[dates]
            a = fut["units"].values
            actuals.append(a)
            errs["XGBoost"].append(recursive_forecast(
                model, hist, dates, sku_map[sku], fut["promo"].values, fut["price"].iloc[0], holidays))
            errs["Seasonal naive"].append(np.tile(hist[-7:], 3)[:HORIZON])
            errs["7-day average"].append(np.full(HORIZON, hist[-7:].mean()))

    A = np.concatenate(actuals)
    metrics = {}
    for name, preds in errs.items():
        P = np.concatenate(preds)
        metrics[name] = {"WMAPE": wmape(A, P), "MAE": float(np.abs(A - P).mean()),
                         "RMSE": float(np.sqrt(((A - P) ** 2).mean()))}

    print(f"\nEvaluation: {N_WINDOWS} windows x {HORIZON}-day forecasts x {len(skus)} products")
    print(pd.DataFrame(metrics).T.round(3))
    base = metrics["Seasonal naive"]["WMAPE"]
    gain = (base - metrics["XGBoost"]["WMAPE"]) / base
    print(f"\nWMAPE reduction vs seasonal naive baseline: {gain:.0%} (guide target: 15-20%)")

    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    joblib.dump({"model": model, "skus": skus, "sku_map": sku_map, "history": df,
                 "metrics": metrics, "importance": importance, "source": source,
                 "holidays": sorted(holidays)}, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
