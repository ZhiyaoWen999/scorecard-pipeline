"""Data IO and target cleaning."""

from __future__ import annotations

import pandas as pd

from .config import PipelineConfig


def load_raw_data(cfg: PipelineConfig) -> pd.DataFrame:
    """Read raw wide-table data from Excel.

    The date column (if present) is parsed into datetime for time splitting.
    """
    df = pd.read_excel(cfg.data_path)
    if cfg.date_col in df.columns:
        df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], errors="coerce")
    return df


def clean_target(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Filter excluded targets and map bad/good to 1/0.

    Any value in `exclude_target_values` is removed.
    Remaining targets are mapped: in bad_target_values -> 1 else 0.
    """
    out = df.copy()
    if cfg.exclude_target_values:
        out = out[~out[cfg.target_col].isin(cfg.exclude_target_values)].copy()
    out[cfg.target_col] = out[cfg.target_col].isin(cfg.bad_target_values).astype(int)
    return out
