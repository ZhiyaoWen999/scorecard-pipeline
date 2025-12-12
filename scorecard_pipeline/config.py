from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class PipelineConfig:
    data_path: Path
    template_path: Path
    output_path: Path
    target_col: str
    exclude_target_values: Sequence[Any]
    bad_target_values: Sequence[Any]
    date_col: str
    oot_days: int
    train_time_quantile: float
    id_cols: Sequence[str]
    categorical_cols: Sequence[str]
    iv_bins: int
    iv_threshold: float
    chi_init_bins: int
    chi_max_bins: int
    chi_min_bin_pct: float
    binning_method: str
    tree_min_samples_leaf_pct: float
    corr_threshold: float
    stepwise_include_p: float
    stepwise_exclude_p: float
    stepwise_max_feats: int
    logreg_class_weight: str | None
    pdo: float
    base_score: float
    base_odds_good_bad: float
    score_bin_width: int
    score_group_percentiles: Sequence[int]


def _as_path(val: str | Path) -> Path:
    return val if isinstance(val, Path) else Path(val)


def load_config(path: Path) -> PipelineConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return PipelineConfig(
        data_path=_as_path(data["data_path"]),
        template_path=_as_path(data["template_path"]),
        output_path=_as_path(data["output_path"]),
        target_col=data.get("target_col", "target"),
        exclude_target_values=data.get("exclude_target_values", []),
        bad_target_values=data.get("bad_target_values", [1]),
        date_col=data.get("date_col", "回溯日期"),
        oot_days=int(data.get("oot_days", 180)),
        train_time_quantile=float(data.get("train_time_quantile", 0.7)),
        id_cols=data.get("id_cols", []),
        categorical_cols=data.get("categorical_cols", []),
        iv_bins=int(data.get("iv_bins", 10)),
        iv_threshold=float(data.get("iv_threshold", 0.02)),
        chi_init_bins=int(data.get("chi_init_bins", 20)),
        chi_max_bins=int(data.get("chi_max_bins", 5)),
        chi_min_bin_pct=float(data.get("chi_min_bin_pct", 0.05)),
        binning_method=str(data.get("binning_method", "chi2")).lower(),
        tree_min_samples_leaf_pct=float(data.get("tree_min_samples_leaf_pct", data.get("chi_min_bin_pct", 0.05))),
        corr_threshold=float(data.get("corr_threshold", 0.7)),
        stepwise_include_p=float(data.get("stepwise_include_p", 0.03)),
        stepwise_exclude_p=float(data.get("stepwise_exclude_p", 0.04)),
        stepwise_max_feats=int(data.get("stepwise_max_feats", 20)),
        logreg_class_weight=data.get("logreg_class_weight", "balanced"),
        pdo=float(data.get("pdo", 50)),
        base_score=float(data.get("base_score", 600)),
        base_odds_good_bad=float(data.get("base_odds_good_bad", 50)),
        score_bin_width=int(data.get("score_bin_width", 25)),
        score_group_percentiles=data.get("score_group_percentiles", list(range(0, 101, 10))),
    )
