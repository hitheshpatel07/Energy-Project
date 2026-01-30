# dashboards/home_page.py
"""
Home page for Energy Analytics with a full-width hero/banner section
that fits the image perfectly behind the welcome text (no gaps).
Only the hero section is full-width — rest of the layout remains unchanged.
Place your banner image at: dashboards/assets/home_banner.jpg
"""

import os
import base64
import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_processing import load_energy_data, select_core_features

DATA_PATH = 'data/owid-energy-data.csv'


@st.cache_data
def load_data(path=DATA_PATH):
    """Load and clean core dataset."""
    df = load_energy_data(path)
    core = select_core_features(df)
    return core


# -------------------- HERO SECTION (full-width only) --------------------
def hero_banner_embedded(image_path="dashboards/assets/home_banner.jpg", height_px=340):
    """
    Full-width hero/banner that fits edge-to-edge only for the banner.
    Embeds the image as base64 so it reliably loads.
    Returns True if applied, False on missing image.
    """
    if not os.path.exists(image_path):
        st.warning(f"Banner image not found: {image_path}")
        return False

    # Read and encode image
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"

    css = f"""
    <style>
    /* HERO WRAPPER: make the banner span full viewport width without changing page padding */
    .hero-wrapper {{
        width: 100vw;
        margin-left: calc(-50vw + 50%);
        margin-right: calc(-50vw + 50%);
    }}

    .hero-container {{
        width: 100%;
        height: {height_px}px;
        position: relative;
        overflow: hidden;
        border-radius: 0px;
    }}

    .hero-bg {{
        position: absolute;
        inset: 0;
        background-image: url("data:{mime};base64,{b64}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        filter: brightness(0.65);
        transform: translateZ(0);
    }}

    .hero-text {{
        position: absolute;
        inset: 0;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        color: white;
        text-align: center;
        z-index: 2;
        padding: 0 20px;
    }}

    .hero-title {{
        font-size: 48px;
        font-weight: 900;
        margin-bottom: 8px;
    }}

    .hero-subtext {{
        font-size: 20px;
        max-width: 900px;
    }}

    /* small responsive tweak */
    @media (max-width: 600px) {{
        .hero-container {{ height: 220px; }}
        .hero-title {{ font-size: 28px; }}
        .hero-subtext {{ font-size: 14px; }}
    }}
    </style>
    """

    html = f"""
    {css}
    <div class="hero-wrapper">
        <div class="hero-container">
            <div class="hero-bg"></div>
            <div class="hero-text">
                <div class="hero-title">🌍World Energy Consumption Detection</div>
                <div class="hero-subtext">🌟Powering Insight. Enabling Change.🌟<br>
                Understand the world’s energy story.Visualize global consumption and emissions.Predict future trends with AI-powered insights.Drive smarter, sustainable decisions.<br><br><br></div>
            </div>
        </div>
    </div>
    """

    st.markdown(html, unsafe_allow_html=True)
    return True


# -------------------- HOME PAGE RENDERER --------------------
def render_home_page():
    # Render hero/banner (only for the top section)
    hero_banner_embedded("dashboards/assets/home_banner.jpg", height_px=340)

    # Continue with the rest of the home page content

    # Load data
    df = load_data()

    # Latest year available
    latest_year = int(df['year'].max())
    st.subheader(f'📌 Global Snapshot — {latest_year}')

    # Choose a default metric available in dataset
    metric_priority = [
        "primary_energy_consumption",
        "final_energy_consumption",
        "energy_per_capita"
    ]

    default_metric = next((col for col in metric_priority if col in df.columns), None)
    if not default_metric:
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        default_metric = numeric_cols[0]

    # Compute global total for selected metric
    global_latest_value = df[df['year'] == latest_year][default_metric].sum()
    st.metric(
        label=f"Total {default_metric.replace('_', ' ').title()} (Global)",
        value=f"{global_latest_value:,.0f}"
    )

    # Top 10 countries (latest year)
    st.markdown("### 🌟 Top 10 Countries by Consumption")
    top10 = (
        df[df["year"] == latest_year]
        .groupby("country")[default_metric]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
        .rename(columns={default_metric: "value"})
    )
    st.table(top10)

    # Global trend plot
    st.markdown(f"### 📈 Global Trend of {default_metric.replace('_',' ').title()}")
    trend = df.groupby("year")[default_metric].sum().reset_index()
    fig1 = px.line(
        trend,
        x="year",
        y=default_metric,
        title=f"Global {default_metric.replace('_',' ').title()} Over Time"
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Top country trends (small multiples)
    st.markdown("### 🔍 Trends of Top Countries")
    top_countries = top10["country"].tolist()[:6]
    subset = df[df["country"].isin(top_countries)]

    fig2 = px.line(
        subset,
        x="year",
        y=default_metric,
        color="country",
        title=f"{default_metric.replace('_',' ').title()} — Top Countries"
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Download latest-year summary
    st.markdown("### 📥 Download Data")
    download_df = df[df["year"] == latest_year][
        ["country", "iso_code", "year", default_metric]
    ]
    csv_bytes = download_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Latest Year Data (CSV)",
        data=csv_bytes,
        file_name=f"energy_latest_{latest_year}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    render_home_page()
