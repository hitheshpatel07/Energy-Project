# dashboards/clustering_page.py
import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import plotly.express as px
import numpy as np

from src.data_processing import load_energy_data, select_core_features

DATA_PATH = 'data/owid-energy-data.csv'

@st.cache_data
def load_core(path=DATA_PATH):
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def render_clustering_page():
    st.title("Country Clustering")
    df = load_core()

    latest_year = int(df['year'].max()) if 'year' in df.columns else None
    if latest_year is None:
        st.error("No 'year' column found in dataset.")
        return

    st.markdown(f"Showing data for year: **{latest_year}**")
    df_latest = df[df['year'] == latest_year].copy()
    if df_latest.empty:
        st.error(f"No data available for year {latest_year}. Check your dataset.")
        return

    # Select numeric features excluding index-like cols
    numeric_cols = [c for c in df_latest.select_dtypes(include='number').columns if c not in ['year']]
    if not numeric_cols:
        st.error("No numeric features available for clustering.")
        return

    st.markdown("### Available numeric features (preview)")
    st.write(numeric_cols)

    # Let user select features to use for clustering
    chosen_features = st.multiselect("Select features to use for clustering (at least 1)", numeric_cols, default=numeric_cols[:3])
    if not chosen_features:
        st.warning("Please select at least one feature to run clustering.")
        return

    # Build feature DataFrame (countries x chosen_features)
    df_feat = df_latest[['country'] + chosen_features].set_index('country')

    # Show missingness per column
    missing_pct = df_feat[chosen_features].isna().mean().round(3)
    st.markdown("### Missingness per chosen feature (fraction missing)")
    st.dataframe(missing_pct.to_frame(name='pct_missing'))

    # Allow user to drop columns with high missingness automatically
    max_missing_allowed = st.slider("Drop columns with missingness > (fraction)", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
    cols_to_drop = missing_pct[missing_pct > max_missing_allowed].index.tolist()
    if cols_to_drop:
        st.markdown(f"Columns that exceed {max_missing_allowed:.2f} missingness and will be dropped: **{cols_to_drop}**")
        df_feat = df_feat.drop(columns=cols_to_drop)
        chosen_features = [c for c in chosen_features if c not in cols_to_drop]
    else:
        st.markdown("No columns exceed the missingness threshold.")

    if len(chosen_features) == 0:
        st.error("All chosen features were dropped due to missingness. Pick other features or increase threshold.")
        return

    # Drop countries with all-NaNs in remaining chosen features
    before_countries = df_feat.shape[0]
    df_feat = df_feat.dropna(how='all', subset=chosen_features)
    dropped_countries = before_countries - df_feat.shape[0]
    if dropped_countries > 0:
        st.markdown(f"Dropped **{dropped_countries}** countries that had no data in the selected features.")

    if df_feat.shape[0] == 0:
        st.error("No countries left after dropping rows/columns. Try another year or different features.")
        return

    # Impute remaining NaNs using median (SimpleImputer) — avoids columns with all-NaNs
    imputer = SimpleImputer(strategy='median')
    try:
        imputed_arr = imputer.fit_transform(df_feat[chosen_features])
    except ValueError as e:
        st.error(f"Imputer failure: {e}")
        return

    # Reconstruct DataFrame
    df_imputed = pd.DataFrame(imputed_arr, index=df_feat.index, columns=chosen_features)

    # Ensure number of clusters is sensible
    max_clusters = min(10, len(df_imputed))
    default_k = min(4, max_clusters)
    n_clusters = st.slider("Number of clusters", min_value=2, max_value=max_clusters, value=default_k)

    # If user picks more clusters than samples, adjust
    if n_clusters >= df_imputed.shape[0]:
        st.warning("Number of clusters >= number of samples; reducing to number_of_samples - 1.")
        if df_imputed.shape[0] > 1:
            n_clusters = df_imputed.shape[0] - 1
        else:
            st.error("Not enough countries to perform clustering (need at least 2).")
            return

    # Scale features
    try:
        scaler = StandardScaler()
        X = scaler.fit_transform(df_imputed[chosen_features])
    except Exception as e:
        st.error(f"Scaling error: {e}")
        return

    # Run KMeans (n_init set safely)
    try:
        km = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
        labels = km.fit_predict(X)
    except Exception as e:
        st.error(f"Clustering failed: {e}")
        return

    df_result = df_imputed.reset_index().rename(columns={'index': 'country'}) if 'country' in df_imputed.index.names else df_imputed.reset_index()
    df_result['cluster'] = labels

    st.markdown("### Cluster counts")
    st.dataframe(df_result['cluster'].value_counts().rename('count').reset_index().rename(columns={'index':'cluster'}))

    # 2D projection for visualization: use SVD for a quick projection
    try:
        if X.shape[1] >= 2:
            U, S, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
            proj = U[:, :2] * S[:2]
            proj_df = pd.DataFrame(proj, columns=['dim1', 'dim2'])
        else:
            proj_df = pd.DataFrame({'dim1': X[:,0], 'dim2': np.random.normal(scale=1e-6, size=X.shape[0])})
    except Exception:
        proj_df = pd.DataFrame(X[:, :2] if X.shape[1] >= 2 else np.column_stack([X[:,0], np.zeros_like(X[:,0])]), columns=['dim1','dim2'])

    plot_df = pd.concat([df_result.reset_index(drop=True), proj_df.reset_index(drop=True)], axis=1)

    fig = px.scatter(plot_df, x='dim1', y='dim2', color=plot_df['cluster'].astype(str),
                     hover_name='country', title='Cluster visualization (2D projection)')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Cluster profiles (centroid means)")
    profiles = df_result.groupby('cluster')[chosen_features].mean().round(3)
    st.dataframe(profiles)

    # Download cluster assignments
    csv = df_result[['country'] + chosen_features + ['cluster']].to_csv(index=False).encode('utf-8')
    st.download_button("Download cluster assignments (CSV)", csv, file_name=f"clusters_{latest_year}.csv", mime='text/csv')
