# src/viz.py
import plotly.express as px
import pandas as pd

def choropleth_year(df: pd.DataFrame, year: int, value_col: str, title: str=''):
    sub = df[df['year']==year].copy()
    if 'iso_code' not in sub.columns:
        raise ValueError('iso_code required for choropleth')
    fig = px.choropleth(
        sub, locations='iso_code', color=value_col,
        hover_name='country', color_continuous_scale='Viridis',
        title=title
    )
    return fig

def timeseries_plotly(df: pd.DataFrame, country: str, value_col: str, title=''):
    sub = df[df['country']==country].sort_values('year')
    fig = px.line(sub, x='year', y=value_col, title=title)
    return fig

def multi_country_compare(df: pd.DataFrame, countries: list, value_col: str, title=''):
    sub = df[df['country'].isin(countries)].sort_values(['country','year'])
    fig = px.line(sub, x='year', y=value_col, color='country', title=title)
    return fig
