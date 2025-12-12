"""Model fitting wrappers.

The pipeline uses `statsmodels.Logit` for both fitting and prediction so that
coefficients, p-values, AIC/BIC and predicted probabilities are produced by a
single model implementation.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _fit_logit_once(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    regularization: str = "none",
    alpha: float = 0.0,
) :
    X_sm = sm.add_constant(X, has_constant="add")
    model = sm.Logit(y, X_sm)
    reg = (regularization or "none").lower()
    if reg in {"l1", "l2"} and alpha > 0:
        l1_wt = 1.0 if reg == "l1" else 0.0
        try:
            return model.fit_regularized(alpha=alpha, L1_wt=l1_wt, disp=False)
        except Exception:
            # Fallback to unregularized fit if regularized fit fails.
            return model.fit(disp=False)
    return model.fit(disp=False)


def fit_statsmodels_logit(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    regularization: str = "none",
    alpha: float = 0.0,
    coef_sign_constraints: Mapping[str, int] | None = None,
    max_sign_iter: int = 5,
) -> tuple[Any, list[str]]:
    """Fit a statsmodels Logit model with optional strategies.

    Strategies supported:
      - regularization: "none" (default) / "l1" / "l2" via fit_regularized
      - coef_sign_constraints: {feature: +1/-1} to enforce coefficient signs.

    Returns:
      (fitted_model, final_feature_list)
    """
    features = list(X.columns)
    constraints = dict(coef_sign_constraints or {})
    for _ in range(max_sign_iter):
        if not features:
            break
        res = _fit_logit_once(X[features], y, regularization=regularization, alpha=alpha)
        if not constraints:
            return res, features

        violations: list[str] = []
        for feat, expected_sign in constraints.items():
            if feat not in features:
                continue
            try:
                exp = int(expected_sign)
            except Exception:
                continue
            coef_val = float(res.params.get(feat, np.nan))
            if np.isnan(coef_val) or coef_val == 0:
                continue
            if exp > 0 and coef_val < 0:
                violations.append(feat)
            if exp < 0 and coef_val > 0:
                violations.append(feat)

        if not violations:
            return res, features
        for v in violations:
            if v in features:
                features.remove(v)

    # Final fit after sign-constraint loop.
    if not features:
        return _fit_logit_once(X, y, regularization=regularization, alpha=alpha), list(X.columns)
    return _fit_logit_once(X[features], y, regularization=regularization, alpha=alpha), features


def predict_proba(sm_model, X: pd.DataFrame) -> pd.Series:
    """Predict bad probability with a fitted statsmodels Logit."""
    X_sm = sm.add_constant(X, has_constant="add")
    # Align columns to training design matrix.
    X_sm = X_sm.reindex(columns=sm_model.params.index, fill_value=0)
    prob = sm_model.predict(X_sm)
    return pd.Series(prob, index=X.index, name="preds0")
