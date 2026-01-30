# src/data_processing.py
import pandas as pd
from typing import List

def load_energy_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    if 'year' in df.columns:
        df['year'] = df['year'].astype(int)
        df['date'] = pd.to_datetime(df['year'], format='%Y')
    return df

def select_core_features(df: pd.DataFrame) -> pd.DataFrame:
    keep = [
        'country','iso_code','year','date','population','gdp',
        'primary_energy_consumption','final_energy_consumption','energy_per_capita'
    ]
    keep = [c for c in keep if c in df.columns]
    return df[keep].copy()

def add_lag_features(df: pd.DataFrame, target_col: str, lags: List[int]=[1,2,3]) -> pd.DataFrame:
    df = df.sort_values(['country','year']).copy()
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df.groupby('country')[target_col].shift(lag)
    return df

def fill_missing_by_country(df: pd.DataFrame, cols: List[str], method: str='ffill') -> pd.DataFrame:
    df = df.sort_values(['country','year']).copy()
    if method == 'ffill':
        df[cols] = df.groupby('country')[cols].ffill().bfill()
    else:
        df[cols] = df[cols].fillna(0)
    return df
