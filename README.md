# Sales Forecasting Dashboard

Interactive Python sales forecasting and analytics with Streamlit, Pandas, Plotly, and Scikit-learn.

## Installation

Requires Python 3.10+.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the URL printed by Streamlit (usually http://localhost:8501).

## Dataset

Upload CSV or XLSX with at least a date column and a numeric sales/revenue column. Select these columns in the dashboard. Missing or invalid rows are discarded, and days without records are filled with zero. Use the included synthetic `sample_sales.csv` or the built-in sample dataset.

## Features

- Daily, weekly, monthly sales charts and weekday seasonality
- Product or region grouping via selectable categorical column
- 7, 14, 30, 60, 90 day forecasts
- Random forest autoregressive model and seasonal-naive baseline
- Chronological holdout evaluation using MAE, RMSE, and WAPE
- Forecast CSV, daily sales CSV, model metrics CSV, and HTML report downloads

## Method and limitations

The model is trained on lagged sales values, rolling 7-day averages, calendar features, and a time index. Predictions are generated recursively for future dates. Historical evaluation holds out the last 7–30 days and trains only on earlier days. No confidence intervals are estimated. Missing dates are interpreted as zero sales; adapt this if your dataset records only business days. This is an educational forecasting tool and not a guarantee of business performance.

## Privacy

Uploaded files are processed by the locally running Streamlit application. Avoid publishing the app publicly without authentication and file-size limits.

## License

MIT License. Copyright (c) 2026 Contributors.
