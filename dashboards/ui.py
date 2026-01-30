# dashboards/ui.py
import streamlit as st

# Small UI helper functions for website-style layout

def inject_css(css_path: str = "dashboards/theme.css"):
    """Load CSS from file and inject into Streamlit app."""
    try:
        with open(css_path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("CSS file not found: " + css_path)

def top_nav(brand: str = "Energy Analytics", links: dict = None):
    """
    Render a top navigation bar.
    links: { "Home": "Home", "Explore": "Explore Data", ... } keys are labels, values are same names used by app routing
    """
    if links is None:
        links = {}
    # simple top bar with brand and subtitle
    nav_html = f"""
    <div class="topbar">
      <div class="brand">{brand}</div>
      <div class="navlinks">
    """
    for label in links.keys():
        nav_html += f'<a class="navlink" href="#">{label}</a>'
    nav_html += "</div></div>"
    st.markdown(nav_html, unsafe_allow_html=True)

def page_header(title: str, subtitle: str = ""):
    st.markdown(f"""
    <div class="hero">
      <h1 class="hero-title">{title}</h1>
      <p class="hero-sub">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def card(title: str, body: str, width: int = 300):
    """Return HTML for a card. Use st.markdown to render."""
    html = f"""
    <div class="card" style="width:{width}px;">
      <div class="card-body">
        <h3>{title}</h3>
        <div class="card-text">{body}</div>
      </div>
    </div>
    """
    return html

def footer(text: str):
    st.markdown(f"""
    <div class="site-footer">
      <div>{text}</div>
    </div>
    """, unsafe_allow_html=True)
