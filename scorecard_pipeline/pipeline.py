from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .binning import build_binning_edges, compute_coarse_iv
from .config import PipelineConfig
from .data import clean_target, load_raw_data
from .model import fit_sklearn_logit, fit_statsmodels_logit
from .report import (
    build_basic_sheet,
    build_corr_sheet,
    build_iv_sheet,
    build_ks_curve_sheet,
    build_model_score_card_sheet,
    build_normal_distribution_sheet,
    build_score_group_sheet,
    build_summary_sheet,
    export_report,
)
from .scoring import compute_scores, score_params
from .selection import compute_vif, drop_correlated_features, stepwise_logit
from .split import split_by_time
from .woe import apply_woe, woe_table


@dataclass
class PipelineArtifacts:
    output_path: Path
    selected_features: list[str]


def run_pipeline(cfg: PipelineConfig) -> PipelineArtifacts:
    df = load_raw_data(cfg)
    df = clean_target(df, cfg)
    if cfg.target_col != "target":
        df = df.rename(columns={cfg.target_col: "target"})

    df_model, df_oot = split_by_time(df, cfg)
    train_raw = df_model[df_model["split"] == "train"].copy()
    valid_raw = df_model[df_model["split"] == "valid"].copy()
    test_raw = valid_raw if not valid_raw.empty else df_oot.copy()

    drop_cols = {"target", cfg.date_col, "split"} | set(cfg.id_cols)
    numeric_cols = [c for c in df_model.select_dtypes(include="number").columns if c not in drop_cols]

    iv_list = []
    for col in numeric_cols:
        iv_val = compute_coarse_iv(train_raw[col], train_raw["target"], bins=cfg.iv_bins)
        if iv_val is not None:
            iv_list.append((col, iv_val))
    df_iv = pd.DataFrame(iv_list, columns=["feature", "iv"]).sort_values("iv", ascending=False)
    iv_keep = df_iv[df_iv["iv"] > cfg.iv_threshold]["feature"].tolist()

    edges_map: dict[str, list[float]] = {}
    woe_tables: dict[str, pd.DataFrame] = {}
    for feat in iv_keep:
        edges = build_binning_edges(
            train_raw[feat],
            train_raw["target"],
            method=cfg.binning_method,
            chi_init_bins=cfg.chi_init_bins,
            chi_max_bins=cfg.chi_max_bins,
            chi_min_bin_pct=cfg.chi_min_bin_pct,
            tree_min_samples_leaf_pct=cfg.tree_min_samples_leaf_pct,
        )
        if not edges:
            continue
        edges_map[feat] = edges
        woe_tables[feat] = woe_table(train_raw[feat], train_raw["target"], edges)

    woe_map = {feat: tab["woe"] for feat, tab in woe_tables.items()}
    train_woe = apply_woe(train_raw, edges_map, woe_map)
    valid_woe = apply_woe(valid_raw, edges_map, woe_map)

    feat_woe_cols = list(train_woe.columns)
    keep_corr, _ = drop_correlated_features(train_woe, feat_woe_cols, cfg.corr_threshold)

    X_all = train_woe[keep_corr].fillna(0)
    y_all = train_raw["target"]
    selected = stepwise_logit(
        X_all,
        y_all,
        keep_corr,
        include_p=cfg.stepwise_include_p,
        exclude_p=cfg.stepwise_exclude_p,
        max_feats=cfg.stepwise_max_feats,
    )
    if not selected:
        selected = keep_corr[: cfg.stepwise_max_feats]

    X_train = train_woe[selected].fillna(0)
    y_train = train_raw["target"]
    X_valid = valid_woe[selected].fillna(0)
    y_valid = valid_raw["target"] if not valid_raw.empty else pd.Series(dtype=int)

    test_woe = apply_woe(test_raw, edges_map, woe_map)
    X_test = test_woe[selected].fillna(0)
    y_test = test_raw["target"] if not test_raw.empty else pd.Series(dtype=int)

    sk_model = fit_sklearn_logit(X_train, y_train, class_weight=cfg.logreg_class_weight)
    sm_model = fit_statsmodels_logit(X_train, y_train)

    factor, offset = score_params(cfg.pdo, cfg.base_score, cfg.base_odds_good_bad)

    train_scores = compute_scores(sk_model, X_train, factor=factor, offset=offset)
    valid_scores = compute_scores(sk_model, X_valid, factor=factor, offset=offset) if not X_valid.empty else pd.Series(dtype=float)
    test_scores = compute_scores(sk_model, X_test, factor=factor, offset=offset)

    train_prob = pd.Series(sk_model.predict_proba(X_train)[:, 1], index=X_train.index, name="preds0")
    valid_prob = (
        pd.Series(sk_model.predict_proba(X_valid)[:, 1], index=X_valid.index, name="preds0") if not X_valid.empty else pd.Series(dtype=float)
    )
    test_prob = pd.Series(sk_model.predict_proba(X_test)[:, 1], index=X_test.index, name="preds0")

    train_scored = pd.DataFrame({"target": y_train, "preds0": train_prob, "score": train_scores})
    valid_scored = pd.DataFrame({"target": y_valid, "preds0": valid_prob, "score": valid_scores})
    test_scored = pd.DataFrame({"target": y_test, "preds0": test_prob, "score": test_scores})

    vif_df = compute_vif(train_woe, selected)
    coefs = pd.Series(np.r_[sk_model.intercept_[0], sk_model.coef_.ravel()], index=["const"] + selected)

    sheets: dict[str, pd.DataFrame] = {
        "Basic": build_basic_sheet(sm_model, y_train, cfg.binning_method),
        "Summary": build_summary_sheet(sm_model, train_woe, selected),
        "IV": build_iv_sheet({k: v for k, v in woe_tables.items() if f"{k}_woe" in selected}),
        "Corr": build_corr_sheet(train_woe, selected),
        "Vif": vif_df,
        "model_Score_Card": build_model_score_card_sheet(train_raw, test_raw, edges_map, woe_tables, coefs, factor),
        "score_grp": build_score_group_sheet(train_scored, test_scored, cfg.score_group_percentiles),
        "train": build_ks_curve_sheet(train_scored),
        "test": build_ks_curve_sheet(test_scored),
        "Normal_distribut_train": build_normal_distribution_sheet(train_scored, cfg.score_bin_width),
        "Normal_distribut_test": build_normal_distribution_sheet(test_scored, cfg.score_bin_width),
    }

    report_artifacts = export_report(cfg, sheets)
    return PipelineArtifacts(output_path=report_artifacts.output_path, selected_features=selected)
