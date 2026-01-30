# src/eda.py
import pandas as pd
import matplotlib.pyplot as plt

def summary_by_country(df: pd.DataFrame, target: str) -> pd.DataFrame:
    s = df.groupby('country')[target].agg(['count','min','max','mean']).sort_values('count', ascending=False)
    return s

def top_n_countries(df: pd.DataFrame, target: str, year:int=None, n:int=10) -> pd.DataFrame:
    d = df if year is None else df[df['year']==year]
    return d.groupby('country')[target].sum().sort_values(ascending=False).head(n).reset_index().rename(columns={target:'value'})

def plot_country_trend(df: pd.DataFrame, country: str, target: str, ax=None):
    sub = df[df['country']==country].sort_values('year')
    if ax is None:
        fig, ax = plt.subplots(figsize=(9,4))
    ax.plot(sub['year'], sub[target])
    ax.set_title(f"{country} — {target}")
    ax.set_xlabel('Year')
    ax.set_ylabel(target)
    return ax
