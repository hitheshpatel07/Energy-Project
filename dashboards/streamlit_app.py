

# dashboards/streamlit_app.py
import streamlit as st
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from welcome_page import render_welcome_page
from explore_page import render_explore_page
from map_page import render_map_page
from forecast_page import render_forecast_page
from predictions_page import render_predictions_page
from insights_page import render_insights_page
from clustering_page import render_clustering_page
from scenario_page import render_scenario_page
from chat_page import render_chat_page
from report_page import render_report_page


# --- Page Registry ---
PAGES = {
    "🏠Home": render_welcome_page,
    "📊Explore Data": render_explore_page,
    "🗺️Global Map": render_map_page,
    "📈Forecasting": render_forecast_page,
    "🤖 ML Predictions": render_predictions_page,
    "💡Auto Insights": render_insights_page,
    "🧩Clustering": render_clustering_page,
    "🎛️Scenario Simulator": render_scenario_page,
    "💬AI Chat (demo)": render_chat_page,
    "📄Report Generator": render_report_page
}
# --- Streamlit Config ---
st.set_page_config(page_title="Energy Analytics", layout="wide")

# --- Session State Initialization ---
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "current_user" not in st.session_state:
    st.session_state["current_user"] = None
if "page" not in st.session_state:
    st.session_state["page"] = "Home"

# --- AUTH CHECK ---
if not st.session_state["authenticated"]:
    render_welcome_page()
    st.stop()

# ---------------------------------------------------------
# ADD SPACING BETWEEN RADIO BUTTONS (CSS)
# ---------------------------------------------------------
st.sidebar.markdown("""
<style>
div.stRadio > div[role='radiogroup'] > label {
    padding-bottom: 10px;   /* space between buttons */
}
</style>
""", unsafe_allow_html=True)
# ---------------------------------------------------------

# --- Sidebar Navigation ---
st.sidebar.title(f"Navigation — {st.session_state.get('current_user','')}")

# Logout button
if st.sidebar.button("Logout"):
    st.session_state["authenticated"] = False
    st.session_state["current_user"] = None
    st.session_state["page"] = "Home"
    render_welcome_page()
    st.stop()

# --- SAFE PAGE HANDLING ---
page_list = list(PAGES.keys())
current_page = st.session_state.get("page", "Home")

# Set index safely (avoid ValueError)
index_value = page_list.index(current_page) if current_page in page_list else 0

selection = st.sidebar.radio(
    "Go to",
    page_list,
    index=index_value
)

st.session_state["page"] = selection

# --- Render Selected Page ---
page = PAGES[selection]
page()
