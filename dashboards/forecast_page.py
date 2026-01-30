# dashboards/forecast_page.py
import streamlit as st
from src.data_processing import load_energy_data, select_core_features
from src.forecasting import prophet_forecast_country

DATA_PATH = 'data/owid-energy-data.csv'

@st.cache_data
def load_core(path=DATA_PATH):
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def render_forecast_page():
    st.title("Forecasting")
    df = load_core()
    countries = sorted(df['country'].dropna().unique())
    country = st.selectbox("Choose country", countries, index=countries.index('India') if 'India' in countries else 0)
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    metric = st.selectbox("Choose metric", [c for c in numeric_cols if c not in ['year']], index=0)
    periods = st.number_input("Years to forecast", min_value=1, max_value=50, value=10)

    if st.button("Run Prophet forecast"):
        try:
            m, fcst = prophet_forecast_country(df, country, metric, periods=int(periods))
            st.write(fcst[['ds','yhat','yhat_lower','yhat_upper']].tail(periods))
            fig = m.plot(fcst)
            st.pyplot(fig)
        except Exception as e:
            st.error(str(e))
