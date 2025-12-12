"""Pipeline configuration.

All parameters are stored in a JSON file and loaded into a strongly typed
`PipelineConfig`. The example config (`config.example.json`) contains only
placeholder paths; your local `config.json` should be git‑ignored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class PipelineConfig:
    """All hyper-parameters and file paths needed by the pipeline.

    Paths:
      - data_path: wide-table modeling data (Excel)
      - template_path: Excel report template
      - output_path: where to write the final report

    Modeling:
      - target_col / exclude_target_values / bad_target_values
      - date_col / oot_days / train_time_quantile
      - iv_* for coarse IV screening
      - binning_method and *_bins for binning
      - corr_threshold and stepwise_* for selection
      - pdo/base_score/base_odds_good_bad for score scaling
    """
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
    save_plots: bool = True
    plot_dir: Path | None = None
    suppress_warnings: bool = True
    use_color: bool = True
    run_eda: bool = True
    eda_output_path: Path | None = None
    eda_plot_dir: Path | None = None
    eda_top_n_corr: int = 10
    eda_max_categories: int = 20
    eda_time_freq: str = "M"
    regularization: str = "none"
    reg_alpha: float = 0.0
    coef_sign_constraints: Mapping[str, int] | None = None
    max_sign_iter: int = 5


def _as_path(val: str | Path) -> Path:
    """Convert json string to Path."""
    return val if isinstance(val, Path) else Path(val)


def load_config(path: Path) -> PipelineConfig:
    """Load PipelineConfig from a json file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    plot_dir_val = data.get("plot_dir")
    eda_output_val = data.get("eda_output_path")
    eda_plot_val = data.get("eda_plot_dir")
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
        save_plots=bool(data.get("save_plots", True)),
        plot_dir=_as_path(plot_dir_val) if plot_dir_val else None,
        suppress_warnings=bool(data.get("suppress_warnings", True)),
        use_color=bool(data.get("use_color", True)),
        run_eda=bool(data.get("run_eda", True)),
        eda_output_path=_as_path(eda_output_val) if eda_output_val else None,
        eda_plot_dir=_as_path(eda_plot_val) if eda_plot_val else None,
        eda_top_n_corr=int(data.get("eda_top_n_corr", 10)),
        eda_max_categories=int(data.get("eda_max_categories", 20)),
        eda_time_freq=str(data.get("eda_time_freq", "M")),
        regularization=str(data.get("regularization", "none")).lower(),
        reg_alpha=float(data.get("reg_alpha", 0.0)),
        coef_sign_constraints=data.get("coef_sign_constraints"),
        max_sign_iter=int(data.get("max_sign_iter", 5)),
    )
