"""Exploratory data analysis (EDA) utilities.

The EDA module generates a lightweight Excel report plus optional seaborn plots.
It mirrors key notebook EDA:
  - target(label) distribution
  - categorical distributions + bad rates
  - top numeric correlations with target
  - bad rate trend over time
  - missing/zero rate summary for numeric variables

Outputs are written to `eda_output_path` / `eda_plot_dir` (or defaults under
the main output directory). EDA is optional and controlled by `run_eda`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .config import PipelineConfig

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:  # pragma: no cover
    plt = None
    sns = None


@dataclass
class EDAArtifacts:
    """Outputs produced by an EDA run."""

    output_path: Path
    plot_dir: Path
    sheets: dict[str, pd.DataFrame]


def _safe_sheet_name(name: str) -> str:
    # Excel sheet name limit is 31 chars; strip forbidden chars.
    cleaned = re.sub(r"[:\\\\/?*\\[\\]]", "_", str(name))
    return cleaned[:31] or "sheet"


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z\\u4e00-\\u9fff]+", "_", str(name)).strip("_")
    return cleaned[:80] or "plot"


def _numeric_columns(df: pd.DataFrame, cfg: PipelineConfig) -> list[str]:
    drop = {"target", cfg.target_col, cfg.date_col} | set(cfg.id_cols)
    return [c for c in df.select_dtypes(include="number").columns if c not in drop]


def _categorical_columns(df: pd.DataFrame, cfg: PipelineConfig) -> list[str]:
    if cfg.categorical_cols:
        return [c for c in cfg.categorical_cols if c in df.columns]
    drop = {"target", cfg.target_col, cfg.date_col} | set(cfg.id_cols)
    return [c for c in df.columns if c not in drop and df[c].dtype == object]


def target_distribution(df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
    """Count and rate of good/bad."""
    if target_col not in df.columns:
        return pd.DataFrame(columns=["target", "count", "rate"])
    counts = df[target_col].value_counts(dropna=False).sort_index()
    total = counts.sum() or 1
    out = pd.DataFrame({"target": counts.index, "count": counts.values})
    out["rate"] = out["count"] / total
    return out


def categorical_distributions(
    df: pd.DataFrame,
    cat_cols: list[str],
    target_col: str = "target",
    max_categories: int = 20,
) -> dict[str, pd.DataFrame]:
    """Per-categorical column count and bad rate."""
    sheets: dict[str, pd.DataFrame] = {}
    for col in cat_cols:
        tmp = df[[col, target_col]].copy()
        tmp[col] = tmp[col].astype(object).fillna("MISSING")
        agg = tmp.groupby(col, dropna=False)[target_col].agg(["count", "mean"]).rename(columns={"mean": "bad_rate"})
        agg = agg.sort_values("count", ascending=False).head(max_categories)
        sheets[f"cat_{col}"] = agg.reset_index().rename(columns={col: "category"})
    return sheets


def top_numeric_corr(
    df: pd.DataFrame,
    numeric_cols: list[str],
    target_col: str = "target",
    top_n: int = 10,
) -> pd.DataFrame:
    """Top-N numeric features by abs correlation with target."""
    if not numeric_cols or target_col not in df.columns:
        return pd.DataFrame(columns=["feature", "corr_abs"])
    corr = df[numeric_cols].corrwith(df[target_col]).abs().sort_values(ascending=False)
    corr = corr.head(top_n)
    return pd.DataFrame({"feature": corr.index, "corr_abs": corr.values})


def bad_rate_by_time(
    df: pd.DataFrame,
    date_col: str,
    target_col: str = "target",
    freq: str = "M",
) -> pd.DataFrame:
    """Bad rate trend by time period (monthly by default)."""
    if date_col not in df.columns or target_col not in df.columns:
        return pd.DataFrame(columns=["period", "count", "bad_rate"])
    tmp = df[[date_col, target_col]].dropna(subset=[date_col]).copy()
    if tmp.empty:
        return pd.DataFrame(columns=["period", "count", "bad_rate"])
    tmp["period"] = tmp[date_col].dt.to_period(freq).dt.to_timestamp()
    agg = tmp.groupby("period")[target_col].agg(["count", "mean"]).rename(columns={"mean": "bad_rate"}).reset_index()
    return agg.sort_values("period")


def missing_summary(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Missing/zero rate summary for numeric variables."""
    rows = []
    n = len(df) or 1
    for col in numeric_cols:
        s = df[col]
        missing_rate = float(s.isna().mean())
        zero_rate = float((s == 0).mean()) if pd.api.types.is_numeric_dtype(s) else np.nan
        rows.append(
            {
                "feature": col,
                "missing_rate": missing_rate,
                "zero_rate": zero_rate,
                "mean": float(s.mean()) if pd.api.types.is_numeric_dtype(s) else np.nan,
                "std": float(s.std()) if pd.api.types.is_numeric_dtype(s) else np.nan,
                "min": float(s.min()) if pd.api.types.is_numeric_dtype(s) else np.nan,
                "max": float(s.max()) if pd.api.types.is_numeric_dtype(s) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _plot_target_dist(df_target: pd.DataFrame, out_path: Path) -> None:
    if plt is None or sns is None or df_target.empty:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    sns.barplot(data=df_target, x="target", y="count", ax=ax, palette="deep")
    ax.set_title("Target Distribution")
    ax.set_xlabel("target")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_bad_rate_time(df_time: pd.DataFrame, out_path: Path) -> None:
    if plt is None or sns is None or df_time.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.lineplot(data=df_time, x="period", y="bad_rate", marker="o", ax=ax)
    ax.set_title("Bad Rate by Time")
    ax.set_xlabel("period")
    ax.set_ylabel("bad_rate")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_top_corr(df_corr: pd.DataFrame, out_path: Path) -> None:
    if plt is None or sns is None or df_corr.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.barplot(data=df_corr.sort_values("corr_abs"), x="corr_abs", y="feature", ax=ax, color="#1f77b4")
    ax.set_title("Top Numeric Corr with Target")
    ax.set_xlabel("|corr|")
    ax.set_ylabel("feature")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_cat_bad_rate(df_cat: pd.DataFrame, out_path: Path, title: str) -> None:
    if plt is None or sns is None or df_cat.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.barplot(data=df_cat, x="bad_rate", y="category", ax=ax, color="#d62728")
    ax.set_title(title)
    ax.set_xlabel("bad_rate")
    ax.set_ylabel("category")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_eda(df: pd.DataFrame, cfg: PipelineConfig) -> EDAArtifacts:
    """Run EDA, export Excel summary and plots."""
    out_dir = cfg.output_path.parent
    output_path = cfg.eda_output_path or (out_dir / "eda_report.xlsx")
    plot_dir = cfg.eda_plot_dir or (out_dir / "eda_figures")
    plot_dir.mkdir(parents=True, exist_ok=True)

    num_cols = _numeric_columns(df, cfg)
    cat_cols = _categorical_columns(df, cfg)

    sheets: dict[str, pd.DataFrame] = {}
    sheets["target_dist"] = target_distribution(df)
    sheets["numeric_corr_top"] = top_numeric_corr(df, num_cols, top_n=cfg.eda_top_n_corr)
    sheets["bad_rate_time"] = bad_rate_by_time(df, cfg.date_col, freq=cfg.eda_time_freq)
    sheets["missing_summary"] = missing_summary(df, num_cols)
    sheets.update(categorical_distributions(df, cat_cols, max_categories=cfg.eda_max_categories))

    # Light numeric cleanup (no template formatting).
    for k, dfi in list(sheets.items()):
        if dfi is None or dfi.empty:
            continue
        numc = dfi.select_dtypes(include="number").columns
        if len(numc) > 0:
            sheets[k][numc] = dfi[numc].astype(float).fillna(0.0).round(4)

    # Excel export.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for name, dfi in sheets.items():
            safe_name = _safe_sheet_name(name)
            dfi.to_excel(writer, sheet_name=safe_name, index=False)

    # Plots.
    if getattr(cfg, "save_plots", True):
        _plot_target_dist(sheets["target_dist"], plot_dir / "target_dist.png")
        _plot_bad_rate_time(sheets["bad_rate_time"], plot_dir / "bad_rate_time.png")
        _plot_top_corr(sheets["numeric_corr_top"], plot_dir / "numeric_corr_top.png")
        for name, dfi in sheets.items():
            if not name.startswith("cat_"):
                continue
            col_name = name[4:]
            fn = _safe_filename(name)
            _plot_cat_bad_rate(dfi, plot_dir / f"{fn}.png", title=f"Bad Rate by {col_name}")

    return EDAArtifacts(output_path=output_path, plot_dir=plot_dir, sheets=sheets)

