# dashboards/map_page.py
import streamlit as st
from src.data_processing import load_energy_data, select_core_features
from src.viz import choropleth_year

DATA_PATH = 'data/owid-energy-data.csv'

@st.cache_data
def load_core(path=DATA_PATH):
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def render_map_page():
    st.title("Global Map")
    df = load_core()
    years = sorted(df['year'].unique())
    year = st.slider("Select year", min_value=int(years[0]), max_value=int(years[-1]), value=int(years[-1]))
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    metric = st.selectbox("Select metric for map", [c for c in numeric_cols if c not in ['year']], index=0)

    st.markdown(f"### Choropleth — {metric} ({year})")
    try:
        fig = choropleth_year(df, year, metric, title=f"{metric} — {year}")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(str(e))
