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

| Method | WMAPE | MAE | RMSE |
|---|---|---|---|
| XGBoost | 0.069 | 7.71 | 10.07 |
| Seasonal naive | 0.124 | 13.93 | 20.86 |
| 7-day average | 0.165 | 18.47 | 24.22 |

- Evaluation: 8 rolling windows of 14-day forecasts for 5 products
- XGBoost reduced WMAPE by about 45% compared with the seasonal naive baseline
- The guide's target was a 15 to 20% reduction, which this model exceeds

## Limitations

- The data is synthetic, so the patterns are cleaner than real retail data and the improvement looks larger than it would in practice.
- There is no ARIMA, LSTM or Temporal Fusion Transformer model, no probabilistic forecasts and no automatic retraining yet.
- Future promotions and holidays are assumed to be known in advance.

## What I learned

I learned how to forecast demand with machine learning: creating lag and rolling-average features, adding calendar, holiday and promotion information, and training an XGBoost model. I compared it with simple baselines using WMAPE, which shows the total forecast error as a share of actual sales, and XGBoost cut the error by about 45% compared with repeating last week's sales. I also learned that multi-day forecasts are made recursively, where each predicted day becomes the input for the next, so errors can build up over longer horizons. The data was synthetic and cleaner than real retail data, so the next step is testing on a real dataset like M5 or Favorita.

## Future improvements

- Add an ARIMA or SARIMA baseline and an LSTM model
- Try the Temporal Fusion Transformer from the guide
- Add SHAP explanations
- Train on a real dataset such as the M5 or Favorita data
- Add automatic retraining and a FastAPI endpoint
