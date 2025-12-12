from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression


def fit_sklearn_logit(X: pd.DataFrame, y: pd.Series, class_weight: str | None = "balanced") -> LogisticRegression:
    model = LogisticRegression(
        max_iter=1000,
        class_weight=class_weight,
        solver="lbfgs",
    )
    model.fit(X, y)
    return model


def fit_statsmodels_logit(X: pd.DataFrame, y: pd.Series):
    X_sm = sm.add_constant(X)
    return sm.Logit(y, X_sm).fit(disp=False)

