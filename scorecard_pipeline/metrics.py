from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def ks_score(y_true: pd.Series, y_prob: pd.Series) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def auc_score(y_true: pd.Series, y_prob: pd.Series) -> float:
    return float(roc_auc_score(y_true, y_prob))


def psi(dist_base: pd.Series, dist_comp: pd.Series, eps: float = 1e-6) -> pd.Series:
    p = dist_base + eps
    q = dist_comp + eps
    return (p - q) * np.log(p / q)

