"""Train/valid/oot split utilities.

The default strategy follows typical credit scorecard practice:
  - Use most recent `oot_days` as OOT.
  - Split remaining modeling window by time quantile into train/valid.
"""

from __future__ import annotations

import pandas as pd

from .config import PipelineConfig


def split_by_time(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into modeling sample and OOT by time.

    Returns:
      df_model: with a new 'split' column ('train'/'valid')
      df_oot: with 'split'='oot' (may be empty)
    """
    if cfg.date_col not in df.columns:
        df = df.copy()
        df["split"] = "train"
        return df, df.iloc[0:0].copy()
    # Define OOT window as the last `oot_days` days.
    max_date = df[cfg.date_col].max()
    cutoff = max_date - pd.Timedelta(days=cfg.oot_days)
    df_model = df[df[cfg.date_col] <= cutoff].copy()
    df_oot = df[df[cfg.date_col] > cutoff].copy()
    # Within modeling sample, split by time quantile into train/valid.
    q = df_model[cfg.date_col].quantile(cfg.train_time_quantile)
    df_model["split"] = df_model[cfg.date_col].apply(lambda t: "train" if t <= q else "valid")
    if not df_oot.empty:
        df_oot["split"] = "oot"
    return df_model, df_oot
