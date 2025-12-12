"""Binning and coarse IV utilities.

This module supports multiple binning strategies for numerical variables:
  - chi2: Chi-square merge (supervised)
  - equal_width: uniform width bins
  - equal_freq / quantile: uniform frequency bins
  - tree: decision-tree supervised bins
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


def chi2_two_bin(good1: int, bad1: int, good2: int, bad2: int) -> float:
    """Compute chi-square statistic between two adjacent bins."""
    total = good1 + bad1 + good2 + bad2
    if total == 0:
        return np.inf
    expect_good1 = (good1 + good2) * (good1 + bad1) / total
    expect_good2 = (good1 + good2) * (good2 + bad2) / total
    expect_bad1 = (bad1 + bad2) * (good1 + bad1) / total
    expect_bad2 = (bad1 + bad2) * (good2 + bad2) / total

    def term(obs: float, exp: float) -> float:
        return 0.0 if exp == 0 else (obs - exp) ** 2 / exp

    return term(good1, expect_good1) + term(good2, expect_good2) + term(bad1, expect_bad1) + term(bad2, expect_bad2)


def chi_merge(
    series: pd.Series,
    y: pd.Series,
    *,
    max_bins: int = 5,
    init_bins: int = 20,
    min_bin_pct: float = 0.05,
) -> list[float] | None:
    """Chi-square based binning.

    Steps:
      1) Start from quantile pre-bins (init_bins).
      2) Merge too-small bins (< min_bin_pct).
      3) Iteratively merge the pair with smallest chi2 until <= max_bins.
    """
    data = pd.DataFrame({"x": series, "y": y}).dropna()
    if data.empty:
        return None
    try:
        cats = pd.qcut(data["x"], q=init_bins, duplicates="drop")
    except ValueError:
        return None
    bins: list[dict[str, float | int]] = []
    for interval, grp in data.groupby(cats):
        # Each pre-bin keeps good/bad/count for chi2 merge.
        bins.append(
            {
                "left": float(interval.left),
                "right": float(interval.right),
                "good": int((grp["y"] == 0).sum()),
                "bad": int((grp["y"] == 1).sum()),
                "count": int(len(grp)),
            }
        )
    min_count = len(data) * min_bin_pct
    i = 0
    while i < len(bins):
        if bins[i]["count"] < min_count and i < len(bins) - 1:
            bins[i]["right"] = bins[i + 1]["right"]
            bins[i]["good"] += bins[i + 1]["good"]
            bins[i]["bad"] += bins[i + 1]["bad"]
            bins[i]["count"] += bins[i + 1]["count"]
            bins.pop(i + 1)
        else:
            i += 1

    # Merge smallest-chi2 neighbors until reaching max_bins.
    while len(bins) > max_bins:
        chi_values = []
        for i in range(len(bins) - 1):
            chi_values.append(
                chi2_two_bin(
                    int(bins[i]["good"]),
                    int(bins[i]["bad"]),
                    int(bins[i + 1]["good"]),
                    int(bins[i + 1]["bad"]),
                )
            )
        min_idx = int(np.argmin(chi_values))
        bins[min_idx]["right"] = bins[min_idx + 1]["right"]
        bins[min_idx]["good"] += bins[min_idx + 1]["good"]
        bins[min_idx]["bad"] += bins[min_idx + 1]["bad"]
        bins[min_idx]["count"] += bins[min_idx + 1]["count"]
        bins.pop(min_idx + 1)

    edges = [float(bins[0]["left"])] + [float(b["right"]) for b in bins]
    edges = sorted(set(edges))
    if len(edges) <= 1:
        return None
    return edges


def compute_coarse_iv(series: pd.Series, y: pd.Series, bins: int = 10) -> float | None:
    """Compute a coarse IV using quantile bins.

    Used for fast screening before expensive supervised binning.
    """
    data = pd.DataFrame({"x": series, "y": y}).dropna(subset=["x", "y"])
    total_good = int((data["y"] == 0).sum())
    total_bad = int((data["y"] == 1).sum())
    if total_good == 0 or total_bad == 0:
        return None
    try:
        cats = pd.qcut(data["x"], q=bins, duplicates="drop")
    except ValueError:
        return None
    iv = 0.0
    for _, g in data.groupby(cats):
        good = int((g["y"] == 0).sum())
        bad = int((g["y"] == 1).sum())
        if good == 0 or bad == 0:
            continue
        dist_good = good / total_good
        dist_bad = bad / total_bad
        woe = np.log(dist_bad / dist_good)
        iv += (dist_bad - dist_good) * woe
    return float(iv)


def equal_width_edges(series: pd.Series, *, max_bins: int) -> list[float] | None:
    """Equal-width bin edges."""
    data = series.dropna()
    if data.empty:
        return None
    min_v = float(data.min())
    max_v = float(data.max())
    if min_v == max_v:
        return None
    edges = np.linspace(min_v, max_v, num=max_bins + 1)
    edges = sorted(set(float(e) for e in edges))
    return edges if len(edges) > 1 else None


def equal_freq_edges(series: pd.Series, *, max_bins: int) -> list[float] | None:
    """Equal-frequency (quantile) bin edges."""
    data = series.dropna()
    if data.empty:
        return None
    try:
        cats = pd.qcut(data, q=max_bins, duplicates="drop")
    except ValueError:
        return None
    edges = [float(cats.cat.categories[0].left)] + [float(iv.right) for iv in cats.cat.categories]
    edges = sorted(set(edges))
    return edges if len(edges) > 1 else None


def tree_edges(
    series: pd.Series,
    y: pd.Series,
    *,
    max_bins: int,
    min_samples_leaf_pct: float,
    random_state: int = 42,
) -> list[float] | None:
    """Decision-tree supervised bin edges.

    The tree is trained on a single feature vs target and split thresholds
    are used as bin cut points.
    """
    data = pd.DataFrame({"x": series, "y": y}).dropna()
    if data.empty:
        return None
    x = data[["x"]].values
    yv = data["y"].values
    if np.nanmin(x) == np.nanmax(x):
        return None
    # Ensure each leaf has enough samples to avoid overfitting.
    min_samples_leaf = max(1, int(len(data) * min_samples_leaf_pct))
    clf = DecisionTreeClassifier(
        max_leaf_nodes=max_bins,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    try:
        clf.fit(x, yv)
    except Exception:
        return None
    thresholds = clf.tree_.threshold
    thresholds = thresholds[thresholds != -2]
    if thresholds.size == 0:
        return None
    edges = [float(data["x"].min())] + [float(t) for t in thresholds] + [float(data["x"].max())]
    edges = sorted(set(edges))
    return edges if len(edges) > 1 else None


def build_binning_edges(
    series: pd.Series,
    y: pd.Series,
    *,
    method: str = "chi2",
    chi_init_bins: int = 20,
    chi_max_bins: int = 5,
    chi_min_bin_pct: float = 0.05,
    tree_min_samples_leaf_pct: float = 0.05,
) -> list[float] | None:
    """Dispatch binning edges by method name."""
    m = method.lower()
    if m in {"chi2", "chi", "chisq", "chi_square"}:
        return chi_merge(series, y, max_bins=chi_max_bins, init_bins=chi_init_bins, min_bin_pct=chi_min_bin_pct)
    if m in {"equal_width", "width", "eqw"}:
        return equal_width_edges(series, max_bins=chi_max_bins)
    if m in {"equal_freq", "quantile", "equal_height", "qcut"}:
        return equal_freq_edges(series, max_bins=chi_max_bins)
    if m in {"tree", "decision_tree", "dt"}:
        return tree_edges(series, y, max_bins=chi_max_bins, min_samples_leaf_pct=tree_min_samples_leaf_pct)
    raise ValueError(f"Unknown binning method: {method}")
