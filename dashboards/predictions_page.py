# dashboards/predictions_page.py
import streamlit as st
from src.data_processing import load_energy_data, select_core_features, add_lag_features
from src.models import train_gbdt_with_imputer, evaluate_timeseries_model_with_pipeline, train_histgbdt
import pandas as pd

DATA_PATH = 'data/owid-energy-data.csv'

@st.cache_data
def load_core(path=DATA_PATH):
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def render_predictions_page():
    st.title("ML Predictions")
    df = load_core()
    countries = sorted(df['country'].dropna().unique())
    country = st.selectbox("Choose country for ML model", countries, index=countries.index('India') if 'India' in countries else 0)
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    # Exclude index-like columns
    candidate_targets = [c for c in numeric_cols if c not in ['year']]
    if not candidate_targets:
        st.error("No numeric target columns available.")
        return
    target = st.selectbox("Choose target metric", candidate_targets, index=0)

    st.markdown("### Prepare lag features")
    dfc = df[df['country']==country].sort_values('year').copy()
    dfc = add_lag_features(dfc, target, lags=[1,2,3])

    # Drop rows where target is NaN (we can't train on missing labels)
    dfc = dfc.dropna(subset=[target]).reset_index(drop=True)

    # Show some rows and missingness info
    st.markdown("#### Sample data (after adding lags)")
    st.dataframe(dfc[[ 'year', target, f'{target}_lag_1', f'{target}_lag_2', f'{target}_lag_3' ]].head(20))

    # Check dataset size
    if dfc.shape[0] < 8:
        st.warning("Not enough data points after preparing features. Need at least ~8 rows to proceed.")
        return

    feature_cols = [f'{target}_lag_{l}' for l in [1,2,3]]
    X = dfc[feature_cols]
    y = dfc[target]

    st.markdown("### Handling missing values")
    st.info("We will use an imputer inside a pipeline (recommended). Alternatively, you can use HistGradientBoosting which accepts NaNs natively.")

    method = st.radio("Choose training method", options=["Pipeline w/ imputer (recommended)", "HistGradientBoosting (native NaN support)"])

    if st.button("Train model"):
        if method == "Pipeline w/ imputer (recommended)":
            # Train pipeline that imputes then scales then fits GBDT
            model = train_gbdt_with_imputer(X, y)
            metrics = evaluate_timeseries_model_with_pipeline(model, X, y, n_splits=3)
            st.write("MAE per fold:", metrics)
            st.success("Pipeline model trained (SimpleImputer + StandardScaler + GBDT).")
        else:
            # HistGradientBoostingRegressor (handles NaNs)
            model = train_histgbdt(X, y)
            metrics = evaluate_timeseries_model_with_pipeline(model, X, y, n_splits=3)
            st.write("MAE per fold:", metrics)
            st.success("HistGradientBoostingRegressor trained (handles NaNs natively).")
