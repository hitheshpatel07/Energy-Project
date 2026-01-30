# dashboards/explore_page.py
import streamlit as st
import pandas as pd
from src.data_processing import load_energy_data, select_core_features, add_lag_features
from src.viz import timeseries_plotly, multi_country_compare

DATA_PATH = 'data/owid-energy-data.csv'

@st.cache_data
def load_core(path=DATA_PATH):
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def render_explore_page():
    st.title("Explore Data")
    df = load_core()

    countries = sorted(df['country'].dropna().unique())
    country = st.selectbox("Select country", countries, index=countries.index('India') if 'India' in countries else 0)
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    metric = st.selectbox("Select metric", [c for c in numeric_cols if c not in ['year']], index=0)

    st.markdown("### Time Series")
    fig = timeseries_plotly(df, country, metric, title=f"{country} — {metric}")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Compare multiple countries")
    chosen = st.multiselect("Choose countries to compare", countries, default=[country] + (countries[1:3] if len(countries)>2 else []))
    if len(chosen) > 0:
        fig2 = multi_country_compare(df, chosen, metric, title=f"{metric} — comparison")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Table (country-year)")
    sub = df[df['country']==country].sort_values('year', ascending=False).reset_index(drop=True)
    st.dataframe(sub.head(200))

    st.markdown("### Add lag features (preview)")
    if st.button("Add lag features (t-1,t-2,t-3) for chosen country"):
        df_lag = add_lag_features(df[df['country']==country].copy(), metric, lags=[1,2,3])
        st.dataframe(df_lag[[ 'year', metric, f'{metric}_lag_1', f'{metric}_lag_2', f'{metric}_lag_3' ]].tail(50))
