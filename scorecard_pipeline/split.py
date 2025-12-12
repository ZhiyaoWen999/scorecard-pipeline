from __future__ import annotations

import pandas as pd

from .config import PipelineConfig


def split_by_time(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if cfg.date_col not in df.columns:
        df = df.copy()
        df["split"] = "train"
        return df, df.iloc[0:0].copy()
    max_date = df[cfg.date_col].max()
    cutoff = max_date - pd.Timedelta(days=cfg.oot_days)
    df_model = df[df[cfg.date_col] <= cutoff].copy()
    df_oot = df[df[cfg.date_col] > cutoff].copy()
    q = df_model[cfg.date_col].quantile(cfg.train_time_quantile)
    df_model["split"] = df_model[cfg.date_col].apply(lambda t: "train" if t <= q else "valid")
    if not df_oot.empty:
        df_oot["split"] = "oot"
    return df_model, df_oot

