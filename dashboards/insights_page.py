# dashboards/insights_page.py
import streamlit as st
import pandas as pd
from src.eda import top_n_countries
from typing import List

DATA_PATH = 'data/owid-energy-data.csv'

@st.cache_data
def load_core(path=DATA_PATH):
    from src.data_processing import load_energy_data, select_core_features
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def auto_insights(df, metric: str, top_n: int=5) -> List[str]:
    insights = []
    latest_year = int(df['year'].max())
    top = top_n_countries(df, metric, year=latest_year, n=top_n)
    insights.append(f"Top {top_n} countries by {metric} in {latest_year}: " + ", ".join(top['country'].tolist()))
    # growth insights (simple)
    recent = df[df['year'].between(latest_year-10, latest_year)]
    growth = recent.groupby('country')[metric].agg(['first','last']).dropna()
    growth['pct'] = (growth['last'] - growth['first']) / growth['first'] * 100
    growth = growth.sort_values('pct', ascending=False).head(5)
    insights.append("Top growth (last 10 years): " + ", ".join([f"{c} ({pct:.1f}%)" for c,pct in zip(growth.index, growth['pct'])]))
    return insights

def render_insights_page():
    st.title("Auto Insights")
    df = load_core()
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    metric = st.selectbox("Choose metric for insights", [c for c in numeric_cols if c not in ['year']], index=0)
    if st.button("Generate insights"):
        with st.spinner("Generating insights..."):
            ins = auto_insights(df, metric)
            for i, s in enumerate(ins):
                st.markdown(f"**Insight {i+1}:** {s}")
