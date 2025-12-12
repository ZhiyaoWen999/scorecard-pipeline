from __future__ import annotations

import pandas as pd

from .config import PipelineConfig


def load_raw_data(cfg: PipelineConfig) -> pd.DataFrame:
    df = pd.read_excel(cfg.data_path)
    if cfg.date_col in df.columns:
        df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], errors="coerce")
    return df


def clean_target(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    out = df.copy()
    if cfg.exclude_target_values:
        out = out[~out[cfg.target_col].isin(cfg.exclude_target_values)].copy()
    out[cfg.target_col] = out[cfg.target_col].isin(cfg.bad_target_values).astype(int)
    return out

