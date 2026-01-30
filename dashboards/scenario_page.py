# dashboards/scenario_page.py
import streamlit as st
import pandas as pd
from src.data_processing import load_energy_data, select_core_features

DATA_PATH = 'data/owid-energy-data.csv'

@st.cache_data
def load_core(path=DATA_PATH):
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def render_scenario_page():
    st.title("Scenario Simulator")
    df = load_core()
    countries = sorted(df['country'].dropna().unique())
    country = st.selectbox("Choose country", countries, index=countries.index('India') if 'India' in countries else 0)
    metric = st.selectbox("Metric to simulate", [c for c in df.select_dtypes(include='number').columns if c not in ['year']], index=0)

    st.markdown("### Adjust scenario inputs")
    gdp_growth = st.slider("Annual GDP growth (%)", -5.0, 10.0, 2.0, 0.1)
    pop_growth = st.slider("Annual population growth (%)", -2.0, 5.0, 1.0, 0.1)
    renewable_increase = st.slider("Increase in renewables share (pp over 10 years)", 0.0, 50.0, 5.0, 0.5)

    if st.button("Run scenario (10 years)"):
        base = df[(df['country']==country)].sort_values('year').tail(1)
        if base.empty:
            st.error("No base data available for this country.")
            return
        base_val = float(base[metric].values[0])
        years = list(range(1,11))
        vals = []
        current = base_val
        for y in years:
            # simplistic model: consumption grows with GDP and population growth, slight offset from renewables
            current = current * (1 + gdp_growth/100.0) * (1 + pop_growth/100.0) * (1 - renewable_increase/100.0 * 0.01)
            vals.append(current)
        out_df = pd.DataFrame({'year_offset': years, 'predicted_'+metric: vals})
        st.line_chart(out_df.set_index('year_offset'))
        st.dataframe(out_df)
