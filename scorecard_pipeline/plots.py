"""Plotting utilities for scorecard evaluation.

Plots are saved as PNGs under a given directory. The module is optional:
if seaborn/matplotlib are unavailable or the data is degenerate, plotting
silently skips.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from .metrics import decile_table

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:  # pragma: no cover
    plt = None
    sns = None


def plot_roc(y_true: pd.Series, y_prob: pd.Series, out_path: Path, *, title: str) -> None:
    """Save ROC curve with AUC."""
    if plt is None:
        return
    y_true = pd.Series(y_true).astype(float)
    y_prob = pd.Series(y_prob).astype(float)
    if y_true.nunique(dropna=True) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, label=f"AUC={auc:.3f}", color="#1f77b4")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ks(df_scored: pd.DataFrame, out_path: Path, *, title: str, bins: int = 10) -> None:
    """Save KS curve using probability deciles on x-axis."""
    if plt is None:
        return
    if df_scored.empty:
        return
    df = df_scored[["target", "preds0"]].dropna()
    if df.empty:
        return

    table, _ = decile_table(df["target"], df["preds0"], bins=bins)
    if table.empty:
        return
    table = table.sort_values("decile").reset_index(drop=True)

    goods = table["samples"] - table["bads"]
    total_good = goods.sum()
    total_bad = table["bads"].sum()
    if total_good == 0 or total_bad == 0:
        return

    cum_good_pct = goods.cumsum() / total_good
    cum_bad_pct = table["cum_bads_pct"]
    ks_vals = (cum_bad_pct - cum_good_pct).abs()
    ks_max = float(np.nanmax(ks_vals))

    x = table["decile"].astype(int) 

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, cum_good_pct, marker="o", label="Cum Good", color="#2ca02c", linewidth=1.5)
    ax.plot(x, cum_bad_pct, marker="o", label="Cum Bad", color="#d62728", linewidth=1.5)
    ax.set_title(f"{title} (KS={ks_max:.3f})")
    ax.set_xlabel("Decile (0=highest risk)")
    ax.set_ylabel("Cumulative %")
    ax.set_xticks(list(x))
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_distribution(df_scored: pd.DataFrame, out_path: Path, *, title: str) -> None:
    """Save score histogram with target split."""
    if plt is None or sns is None:
        return
    if df_scored.empty or "score" not in df_scored.columns:
        return
    df = df_scored[["score", "target"]].dropna(subset=["score"]).copy()
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(
        data=df,
        x="score",
        hue="target",
        bins=30,
        stat="density",
        common_norm=False,
        element="step",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_lift(y_true: pd.Series, y_prob: pd.Series, out_path: Path, *, title: str, bins: int = 10) -> None:
    """Save lift plot based on probability deciles."""
    if plt is None:
        return
    table, _ = decile_table(y_true, y_prob, bins=bins)
    if table.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(table["decile"], table["lift_cum"], marker="o", label="Cumulative Lift", color="#9467bd")
    ax.bar(table["decile"], table["lift_single"], alpha=0.3, label="Single Lift", color="#9467bd")
    ax.set_title(title)
    ax.set_xlabel("Decile (0=highest risk)")
    ax.set_ylabel("Lift")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_standard_plots(
    sets_scored: dict[str, pd.DataFrame],
    out_dir: Path,
    *,
    bins: int = 10,
) -> list[Path]:
    """Save ROC/KS/score distribution/lift plots for each dataset."""
    if plt is None:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for name, df in sets_scored.items():
        if df.empty:
            continue
        roc_path = out_dir / f"roc_{name}.png"
        ks_path = out_dir / f"ks_{name}.png"
        dist_path = out_dir / f"score_dist_{name}.png"
        lift_path = out_dir / f"lift_{name}.png"
        try:
            plot_roc(df["target"], df["preds0"], roc_path, title=f"ROC - {name}")
            plot_ks(df, ks_path, title=f"KS Curve - {name}", bins=bins)
            plot_score_distribution(df, dist_path, title=f"Score Distribution - {name}")
            plot_lift(df["target"], df["preds0"], lift_path, title=f"Lift - {name}", bins=bins)
            saved.extend([roc_path, ks_path, dist_path, lift_path])
        except Exception:
            # Plotting should never break the pipeline.
            continue
    return saved
