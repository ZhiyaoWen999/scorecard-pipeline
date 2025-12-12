"""Score scaling (PDO/BASE) and score computation.

Scores are computed from the fitted Logit linear predictor:
    score = offset - factor * logit
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def score_params(pdo: float, base_score: float, base_odds_good_bad: float) -> tuple[float, float]:
    """Compute (factor, offset) for PDO score transformation.

    score = offset - factor * logit
    where factor = PDO / ln(2).
    """
    log_odds_base = np.log(1 / base_odds_good_bad)
    factor = pdo / np.log(2)
    offset = base_score + factor * log_odds_base
    return float(factor), float(offset)


def compute_scores(sm_model, X: pd.DataFrame, *, factor: float, offset: float) -> pd.Series:
    """Compute score for each sample from a fitted statsmodels Logit model."""
    X_sm = sm.add_constant(X, has_constant="add")
    X_sm = X_sm.reindex(columns=sm_model.params.index, fill_value=0)
    logit = X_sm.values @ sm_model.params.values
    score = offset - factor * logit
    return pd.Series(score, index=X.index, name="score")
