from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def score_params(pdo: float, base_score: float, base_odds_good_bad: float) -> tuple[float, float]:
    log_odds_base = np.log(1 / base_odds_good_bad)
    factor = pdo / np.log(2)
    offset = base_score + factor * log_odds_base
    return float(factor), float(offset)


def compute_scores(model: LogisticRegression, X: pd.DataFrame, *, factor: float, offset: float) -> pd.Series:
    logit = float(model.intercept_[0]) + X.values @ model.coef_.ravel()
    score = offset - factor * logit
    return pd.Series(score, index=X.index, name="score")

