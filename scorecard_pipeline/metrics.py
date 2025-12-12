"""Common model metrics.

This module mirrors the notebook evaluation utilities and is reusable across
pipelines. It includes:
  - AUC / KS / Gini
  - decile (lift/KS) tables based on predicted probability
  - threshold (cut) tables based on score
  - PSI calculation based on raw series (quantile bins from base)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def ks_score(y_true: pd.Series, y_prob: pd.Series) -> float:
    """Kolmogorov–Smirnov statistic for binary classification."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def auc_score(y_true: pd.Series, y_prob: pd.Series) -> float:
    """ROC-AUC."""
    return float(roc_auc_score(y_true, y_prob))


def gini_score(y_true: pd.Series, y_prob: pd.Series) -> float:
    """Gini coefficient derived from AUC."""
    auc = auc_score(y_true, y_prob)
    return float(2 * auc - 1)


def roc_metrics(y_true: pd.Series, y_prob: pd.Series) -> dict[str, float]:
    """Compute a bundle of standard binary-classification metrics."""
    auc = auc_score(y_true, y_prob)
    ks = ks_score(y_true, y_prob)
    gini = 2 * auc - 1
    bad_rate = float(y_true.mean()) if len(y_true) else np.nan
    return {"auc": float(auc), "ks": float(ks), "gini": float(gini), "bad_rate": bad_rate}


def decile_table(y_true: pd.Series, y_prob: pd.Series, bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Build a probability decile table (0=highest risk).

    Columns follow the notebook:
      samples, bads, bad_rate, cum_samples_pct, cum_bads_pct,
      lift_single, lift_cum, ks_cum.
    """
    df = pd.DataFrame({"y": y_true, "prob": y_prob}).dropna()
    if df.empty:
        return pd.DataFrame(), np.nan

    # 0 decile is highest risk: sort by prob descending via negative rank.
    df["decile"] = pd.qcut(-df["prob"].rank(method="first"), bins, labels=False, duplicates="drop")
    total = len(df)
    total_bad = int((df["y"] == 1).sum())
    total_good = total - total_bad
    grp = df.groupby("decile", dropna=False)

    table = pd.DataFrame({"samples": grp.size(), "bads": grp["y"].sum()})
    table["bad_rate"] = table["bads"] / table["samples"]
    table["cum_samples_pct"] = table["samples"].cumsum() / total
    table["cum_bads_pct"] = table["bads"].cumsum() / total_bad if total_bad else np.nan

    base_bad_rate = total_bad / total if total else np.nan
    table["lift_single"] = table["bad_rate"] / base_bad_rate if base_bad_rate else np.nan
    table["lift_cum"] = table["cum_bads_pct"] / table["cum_samples_pct"]

    cum_goods_pct = (table["samples"] - table["bads"]).cumsum() / total_good if total_good else np.nan
    table["ks_cum"] = (table["cum_bads_pct"] - cum_goods_pct).abs()

    return table.reset_index(), float(base_bad_rate)


def threshold_table(
    df: pd.DataFrame,
    *,
    score_col: str = "score",
    target_col: str = "target",
    percentiles: list[int] | None = None,
    cuts: list[float] | None = None,
) -> pd.DataFrame:
    """Build score threshold performance table.

    For each threshold (default percentiles on train scores), compute:
      throughput: % samples kept (score >= thr)
      bad_rate: bads / samples kept
      coverage_bad: bads kept / total bads
      lift: bad_rate / base_bad_rate
      samples: count kept
    """
    df_in = df[[score_col, target_col]].dropna(subset=[score_col]).copy()
    if df_in.empty:
        return pd.DataFrame(columns=["threshold", "throughput", "bad_rate", "coverage_bad", "lift", "samples"])

    if cuts is None:
        if percentiles is None:
            percentiles = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        cuts = list(np.percentile(df_in[score_col], percentiles))
    cuts = sorted(set(float(c) for c in cuts))

    total = len(df_in)
    total_bad = int((df_in[target_col] == 1).sum())
    base_bad_rate = total_bad / total if total else np.nan

    rows = []
    for thr in cuts:
        sel = df_in[df_in[score_col] >= thr]
        samples = len(sel)
        if samples == 0:
            rows.append(
                {
                    "threshold": thr,
                    "throughput": 0.0,
                    "bad_rate": np.nan,
                    "coverage_bad": 0.0,
                    "lift": np.nan,
                    "samples": 0,
                }
            )
            continue
        bads = int((sel[target_col] == 1).sum())
        bad_rate = bads / samples
        coverage_bad = bads / total_bad if total_bad else np.nan
        lift = bad_rate / base_bad_rate if base_bad_rate else np.nan
        rows.append(
            {
                "threshold": thr,
                "throughput": samples / total if total else np.nan,
                "bad_rate": bad_rate,
                "coverage_bad": coverage_bad,
                "lift": lift,
                "samples": samples,
            }
        )

    return pd.DataFrame(rows)


def psi_calc(base_series: pd.Series, target_series: pd.Series, bins: int = 20, eps: float = 1e-6) -> float:
    """Compute scalar PSI between two raw series.

    Bin cut points are derived from `base_series` quantiles so that the two
    distributions share the same bins.
    """
    base = base_series.replace([np.inf, -np.inf], np.nan).dropna()
    tgt = target_series.replace([np.inf, -np.inf], np.nan).dropna()
    if base.empty or tgt.empty:
        return float("nan")

    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.unique(np.quantile(base, quantiles))
    if len(cuts) <= 2:
        return float("nan")

    base_counts, _ = np.histogram(base, bins=cuts)
    tgt_counts, _ = np.histogram(tgt, bins=cuts)
    base_dist = base_counts / base_counts.sum()
    tgt_dist = tgt_counts / tgt_counts.sum()
    psi_val = np.sum((base_dist - tgt_dist) * np.log((base_dist + eps) / (tgt_dist + eps)))
    return float(psi_val)


def psi_table(
    base_df: pd.DataFrame,
    target_df: pd.DataFrame,
    features: Sequence[str],
    *,
    bins: int = 20,
) -> pd.DataFrame:
    """Compute PSI for a list of features between two datasets."""
    rows = []
    for feat in features:
        if feat not in base_df.columns or feat not in target_df.columns:
            continue
        rows.append({"feature": feat, "psi": psi_calc(base_df[feat], target_df[feat], bins=bins)})
    return pd.DataFrame(rows)


def psi(dist_base: pd.Series, dist_comp: pd.Series, eps: float = 1e-6) -> pd.Series:
    """Population Stability Index per bin."""
    p = dist_base + eps
    q = dist_comp + eps
    return (p - q) * np.log(p / q)
