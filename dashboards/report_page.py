# dashboards/report_page.py
import streamlit as st
import pandas as pd
from src.data_processing import load_energy_data, select_core_features
import io

DATA_PATH = 'data/owid-energy-data.csv'

@st.cache_data
def load_core(path=DATA_PATH):
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def render_report_page():
    st.title("Report Generator")
    df = load_core()
    countries = sorted(df['country'].dropna().unique())
    country = st.selectbox("Choose country", countries, index=countries.index('India') if 'India' in countries else 0)
    metric = st.selectbox("Choose metric", [c for c in df.select_dtypes(include='number').columns if c not in ['year']], index=0)
    years = st.slider("Select year range", int(df['year'].min()), int(df['year'].max()), (int(df['year'].max())-10, int(df['year'].max())))
    if st.button("Generate simple CSV report"):
        rpt = df[(df['country']==country) & (df['year'].between(years[0], years[1]))][['country','year',metric]]
        buf = io.StringIO()
        rpt.to_csv(buf, index=False)
        st.download_button("Download CSV report", data=buf.getvalue().encode('utf-8'), file_name=f"{country}_report_{years[0]}_{years[1]}.csv")
