# dashboards/chat_page.py
import streamlit as st
import os
import pandas as pd
import matplotlib.pyplot as plt
import io
from typing import List, Dict

from src.data_processing import load_energy_data, select_core_features
from src.chat_agent import GeminiRAGClient

DATA_PATH = "data/owid-energy-data.csv"
PLOT_DIR = "tmp_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

@st.cache_data
def load_core(path=DATA_PATH):
    df = load_energy_data(path)
    core = select_core_features(df)
    return core

def compute_top_growth(df: pd.DataFrame, metric: str, start_year: int, end_year: int, top_n: int = 10) -> pd.DataFrame:
    """
    Compute percentage growth of `metric` between start_year and end_year per country.
    Returns a DataFrame with country, start, end, pct_change.
    """
    a = df[df['year'] == start_year][['country', metric]].set_index('country')
    b = df[df['year'] == end_year][['country', metric]].set_index('country')
    combined = a.join(b, lsuffix='_start', rsuffix='_end', how='inner').dropna()
    combined['pct_change'] = (combined[f'{metric}_end'] - combined[f'{metric}_start']) / combined[f'{metric}_start'] * 100
    res = combined.reset_index().rename(columns={f'{metric}_start': 'start', f'{metric}_end': 'end'})[['country','start','end','pct_change']]
    res = res.sort_values('pct_change', ascending=False).head(top_n)
    return res

def plot_country_trend(df: pd.DataFrame, country: str, metric: str, path: str):
    sub = df[df['country'] == country].sort_values('year')
    plt.figure(figsize=(8,4))
    plt.plot(sub['year'], sub[metric], marker='o')
    plt.title(f"{country} — {metric} (trend)")
    plt.xlabel("Year")
    plt.ylabel(metric)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def render_chat_page():
    st.title("AI Chat Analyst")
    st.markdown("""
    Ask natural-language questions. For analysis requests (growth, compare, trends) the app will run the computation locally and
    then ask Gemini to write a ChatGPT-like reply using the computed facts and any generated plots.
    """)

    df = load_core()
    docs = []
    # prepare docs for retrieval (per-country latest-year summary)
    latest_year = int(df['year'].max()) if 'year' in df.columns else None
    if latest_year:
        for country, g in df.groupby('country'):
            latest = g[g['year'] == latest_year]
            if latest.empty: 
                continue
            row = latest.iloc[0].to_dict()
            parts = [f"Country: {country}", f"Year: {latest_year}"]
            for k, v in row.items():
                if k in ('country','iso_code','year','date') or v is None:
                    continue
                if isinstance(v, (int,float)) or (isinstance(v,str) and len(v)<120):
                    parts.append(f"{k}: {v}")
            docs.append(" | ".join(parts))

    st.write(f"Prepared {len(docs)} documents for retrieval.")

    agent = GeminiRAGClient()
    agent.build_index(docs)

    q = st.text_input("Enter your question (e.g., 'Which countries had the largest growth in primary energy consumption from 2010 to 2020?')")

    col1, col2 = st.columns([3,1])
    with col2:
        top_k = st.slider("Retrieved snippets (top k)", 1, 10, 5)
        style = st.selectbox("Response style", ["paragraph","bullets","numbered","summary"], index=0)
        max_chars = st.slider("Max answer characters", 200, 4000, 1500, step=100)

    # Intent detection (very simple keyword-based)
    def detect_intent(q: str) -> str:
        ql = q.lower()
        if any(x in ql for x in ["growth", "increase", "largest growth", "biggest growth", "grew"]):
            return "growth"
        if any(x in ql for x in ["trend", "trend of", "how has", "over time", "change over"]):
            return "trend"
        if any(x in ql for x in ["compare", "vs", "versus"]):
            return "compare"
        if any(x in ql for x in ["top", "highest", "largest", "rank"]):
            return "top"
        return "general"

    if st.button("Ask"):
        if not q.strip():
            st.warning("Please type a question.")
        else:
            intent = detect_intent(q)
            extra_context = ""
            image_info: List[Dict[str,str]] = []

            # Handle growth intent: parse years and metric from question heuristically
            if intent == "growth":
                # try to find years in text (simple)
                import re
                years = re.findall(r"(19|20)\d{2}", q)
                years = list(map(int, years)) if years else []
                if len(years) >= 2:
                    start_year, end_year = years[0], years[1]
                else:
                    # default: 10-year window
                    end_year = latest_year
                    start_year = end_year - 10 if end_year else None

                # heuristic for metric
                metric = None
                for m in ["primary_energy_consumption","final_energy_consumption","energy_per_capita","population","gdp"]:
                    if m.replace('_',' ') in q.lower() or m in q.lower():
                        metric = m
                        break
                if not metric:
                    # default to primary_energy_consumption if present
                    metric = "primary_energy_consumption" if "primary_energy_consumption" in df.columns else df.select_dtypes(include='number').columns[0]

                if start_year is None or end_year is None:
                    st.warning("Could not determine years. Please specify start and end year (e.g., '2010 to 2020').")
                    return

                # compute top growth
                try:
                    growth_df = compute_top_growth(df, metric, start_year, end_year, top_n=10)
                    if growth_df.empty:
                        st.warning("No countries had complete data for those years/metric.")
                        # still fallback to retrieval
                        extra_context = ""
                    else:
                        # build extra_context string
                        lines = []
                        for i, row in growth_df.head(5).iterrows():
                            lines.append(f"{row['country']}: {row['pct_change']:.1f}% ({row['start']} -> {row['end']:.1f})")
                        extra_context = f"Top growth {metric} from {start_year} to {end_year}:\n" + "\n".join(lines)
                        # make a plot of top country trend (top 1)
                        top_country = growth_df.iloc[0]['country']
                        plot_path = os.path.join(PLOT_DIR, f"trend_{top_country.replace(' ','_')}.png")
                        try:
                            plot_country_trend(df, top_country, metric, plot_path)
                            image_info.append({"path": plot_path, "caption": f"{top_country} {metric} trend {start_year}-{end_year}"})
                        except Exception as e:
                            st.warning(f"Failed to plot trend: {e}")
                except Exception as e:
                    st.warning(f"Growth computation failed: {e}")
                    extra_context = ""

            elif intent == "trend":
                # attempt to find a country in the question
                found_country = None
                for country in df['country'].unique():
                    if country.lower() in q.lower():
                        found_country = country
                        break
                # choose metric similarly
                metric = None
                for m in ["energy_per_capita","primary_energy_consumption","final_energy_consumption","population","gdp"]:
                    if m.replace('_',' ') in q.lower() or m in q.lower():
                        metric = m
                        break
                if not metric:
                    metric = "primary_energy_consumption" if "primary_energy_consumption" in df.columns else df.select_dtypes(include='number').columns[0]

                if found_country:
                    # create plot for that country and attach as image
                    plot_path = os.path.join(PLOT_DIR, f"trend_{found_country.replace(' ','_')}_{metric}.png")
                    try:
                        plot_country_trend(df, found_country, metric, plot_path)
                        image_info.append({"path": plot_path, "caption": f"{found_country} {metric} trend"})
                        extra_context = f"Plotted the time series for {found_country} for metric {metric}."
                    except Exception as e:
                        st.warning(f"Plotting failed: {e}")
                        extra_context = ""
                else:
                    st.info("No country explicitly found in question. I will retrieve snippets and ask Gemini to summarize trends if possible.")
                    extra_context = ""

            elif intent in ("compare","top"):
                # For compare/top, do a top-5 summary by latest year for a metric
                metric = None
                for m in ["primary_energy_consumption","final_energy_consumption","energy_per_capita","population","gdp"]:
                    if m.replace('_',' ') in q.lower() or m in q.lower():
                        metric = m
                        break
                if not metric:
                    metric = "primary_energy_consumption" if "primary_energy_consumption" in df.columns else df.select_dtypes(include='number').columns[0]
                # compute top 5 in latest year
                try:
                    topN = 5
                    top_df = df[df['year']==latest_year].groupby('country')[metric].sum().dropna().sort_values(ascending=False).head(topN).reset_index()
                    lines = [f"{r['country']}: {r[metric]:,.0f}" for _, r in top_df.iterrows()]
                    extra_context = f"Top {topN} countries by {metric} in {latest_year}:\n" + "\n".join(lines)
                except Exception as e:
                    st.warning(f"Top computation failed: {e}")
                    extra_context = ""

            else:
                # general: no extra computation
                extra_context = ""

            # Now call the agent with extra_context and image_info
            with st.spinner("Retrieving and composing answer (Gemini + tools)..."):
                res = agent.answer(q, top_k=top_k, response_style=style, extra_context=extra_context or None, image_info=image_info, max_output_chars=max_chars)

            st.markdown("### Answer")
            # render nicely
            if style in ("bullets","numbered"):
                st.code(res.get("answer",""), language=None)
            else:
                st.write(res.get("answer",""))

            # show images inline if any
            if image_info:
                st.markdown("### Attached image(s)")
                for info in image_info:
                    try:
                        st.image(info['path'], caption=info.get('caption',''), use_column_width=True)
                    except Exception as e:
                        st.warning(f"Failed to display image {info.get('path')}: {e}")

            if res.get("raw") is not None:
                with st.expander("Show raw provider response"):
                    st.write(res["raw"])

            st.markdown("### Retrieved snippets (sources)")
            for i, (doc, score) in enumerate(res.get("retrieved", []), start=1):
                st.write(f"**Snippet {i}** — score: {score:.4f}")
                st.write(doc)

    st.markdown("---")
    st.markdown("**Notes:**")
    st.markdown("- This page runs local computations (growth/top/trend) when your question requests analysis, and attaches plots to the answer.")
    st.markdown("- The model is instructed to use only provided snippets and computed facts to avoid hallucination.")
