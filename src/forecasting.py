# src/forecasting.py
from prophet import Prophet
import pandas as pd

def prophet_forecast_country(df, country: str, value_col: str, periods: int=10):
    sub = df[df['country']==country][['date', value_col]].dropna().rename(columns={'date':'ds', value_col:'y'})
    if sub.shape[0] < 5:
        raise ValueError('Not enough data points for forecasting')
    m = Prophet(yearly_seasonality=True)
    m.fit(sub)
    future = m.make_future_dataframe(periods=periods, freq='Y')
    fcst = m.predict(future)
    return m, fcst
