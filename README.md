# DemandCast: Demand Forecasting

A machine learning app that forecasts daily product demand for the next 7 to 28 days and compares the model with simple baselines. It follows the basic and intermediate levels of the DemandCast project: feature engineering, baselines, evaluation with WMAPE, and an XGBoost model.

## How it works

1. **Data:** `train.py` uses `sales.csv` (columns: date, sku, units, promo, price) if it is in the folder. Otherwise it generates about 3 years of daily sales for 5 products, with weekly and yearly patterns, holidays, promotions and a trend.
2. **Features:** lag features (1, 7, 14 and 28 days ago), 7-day and 28-day rolling averages, day of week, month, holiday flag, promotion flag and price.
3. **Baselines:** seasonal naive (repeat the last 7 days) and a 7-day moving average.
4. **Model:** XGBoost regressor trained on the features.
5. **Forecasting:** multi-day forecasts are made recursively: each predicted day is fed back in as the lag for the next day.
6. **Evaluation:** 8 rolling windows of 14-day forecasts at the end of the data, scored with WMAPE, MAE and RMSE.
7. **Dashboard:** `app.py` (Streamlit) lets you pick a product, choose the forecast length, switch a promotion on or off, and see the forecast chart and table.

## Tech stack

Python, XGBoost, pandas, NumPy, joblib, Streamlit

## Run it locally

```
pip install xgboost pandas numpy joblib streamlit
python train.py
streamlit run app.py
```

`app.py` imports from `train.py`, so keep both files in the same folder.

## Screenshots

![Forecast dashboard](screenshot1.png)
![Forecast with a promotion](screenshot2.png)

## Results

Write your own numbers here after running `python train.py`:

| Method | WMAPE | MAE | RMSE |
|---|---|---|---|
| XGBoost | | | |
| Seasonal naive | | | |
| 7-day average | | | |

The guide's target is a 15 to 20% WMAPE reduction versus the baseline.

## Limitations

- The data is synthetic, so the patterns are cleaner than real retail data and the improvement looks larger than it would in practice.
- There is no ARIMA, LSTM or Temporal Fusion Transformer model, no probabilistic forecasts and no automatic retraining yet.
- Future promotions and holidays are assumed to be known in advance.

## What I learned

Write 2 or 3 sentences in your own words, for example why baselines matter, what lag features are, and why recursive forecasting accumulates errors.

## Future improvements

- Add an ARIMA or SARIMA baseline and an LSTM model
- Try the Temporal Fusion Transformer from the guide
- Add SHAP explanations
- Train on a real dataset such as the M5 or Favorita data
- Add automatic retraining and a FastAPI endpoint
