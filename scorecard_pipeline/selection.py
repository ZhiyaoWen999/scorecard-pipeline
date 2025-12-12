"""Feature selection helpers.

Includes:
  - correlation-based pruning
  - stepwise logistic regression by p-values
  - VIF calculation
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def drop_correlated_features(df_woe: pd.DataFrame, features: Sequence[str], threshold: float) -> tuple[list[str], list[str]]:
    """Greedy correlation pruning.

    Keeps the first feature, then drops any candidate that has correlation
    >= threshold with any already-kept feature.
    """
    keep: list[str] = []
    dropped: list[str] = []
    for col in features:
        if not keep:
            keep.append(col)
            continue
        corr_with_keep = [
            abs(np.corrcoef(df_woe[col].fillna(0), df_woe[k].fillna(0))[0, 1]) for k in keep
        ]
        if max(corr_with_keep) < threshold:
            keep.append(col)
        else:
            dropped.append(col)
    return keep, dropped


def stepwise_logit(
    X: pd.DataFrame,
    y: pd.Series,
    candidates: Sequence[str],
    *,
    include_p: float,
    exclude_p: float,
    max_feats: int,
) -> list[str]:
    """Bidirectional stepwise selection using statsmodels Logit p-values."""
    selected: list[str] = []
    remaining = list(candidates)
    changed = True
    while changed and remaining and len(selected) < max_feats:
        changed = False
        best_p = None
        best_feat = None
        # Forward step: try adding the candidate with smallest p-value.
        for feat in remaining:
            feats = selected + [feat]
            try:
                model = sm.Logit(y, sm.add_constant(X[feats])).fit(disp=False)
            except Exception:
                continue
            pvals = model.pvalues.drop("const", errors="ignore")
            pval = float(pvals.get(feat, 1.0))
            if best_p is None or pval < best_p:
                best_p = pval
                best_feat = feat
        if best_p is not None and best_p <= include_p and best_feat is not None:
            selected.append(best_feat)
            remaining.remove(best_feat)
            changed = True

        # Backward step: remove any selected feature with p >= exclude_p.
        while selected:
            try:
                model = sm.Logit(y, sm.add_constant(X[selected])).fit(disp=False)
            except Exception:
                break
            pvals = model.pvalues.drop("const", errors="ignore")
            worst_feat = pvals.idxmax()
            worst_p = float(pvals.max()) if not pvals.empty else 0.0
            if worst_p >= exclude_p:
                selected.remove(worst_feat)
                changed = True
            else:
                break
    return selected


def compute_vif(df_woe: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Compute VIF for each feature (after WOE)."""
    X = df_woe[list(features)].fillna(0)
    vifs = []
    for i, col in enumerate(X.columns):
        vifs.append({"Stat_index": col, "VIF": float(variance_inflation_factor(X.values, i))})
    return pd.DataFrame(vifs)
