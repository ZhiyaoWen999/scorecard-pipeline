"""Main orchestration of the scorecard pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import os
import sys
import time
import warnings
from contextlib import contextmanager
from itertools import cycle
from threading import Event, Thread

import pandas as pd

from .binning import build_binning_edges, compute_coarse_iv
from .config import PipelineConfig
from .data import clean_target, load_raw_data
from .eda import run_eda
from .model import fit_statsmodels_logit, predict_proba
from .metrics import roc_metrics, psi_table, threshold_table
from .plots import save_standard_plots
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


_STAGE_ICONS = {
    "load": "[DATA]",
    "eda": "[EDA]",
    "split": "[SPLIT]",
    "iv": "[IV]",
    "binning": "[BIN]",
    "selection": "[SELECT]",
    "fit": "[MODEL]",
    "score": "[SCORE]",
    "metrics": "[METRIC]",
    "export": "[EXPORT]",
}

_STAGE_COLORS = {
    "load": "cyan",
    "eda": "cyan",
    "split": "blue",
    "iv": "magenta",
    "binning": "yellow",
    "selection": "green",
    "fit": "green",
    "score": "cyan",
    "metrics": "magenta",
    "export": "white",
}

_COLOR_CODES = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "cyan": "\033[36m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "yellow": "\033[33m",
    "green": "\033[32m",
    "white": "\033[37m",
}

def _progress_bar(step: int, total: int, width: int = 18) -> str:
    filled = int(width * step / total)
    return "[" + "=" * filled + " " * (width - filled) + "]"


def _maybe_color(text: str, color: str | None, use_color: bool) -> str:
    if not use_color:
        return text
    if os.environ.get("NO_COLOR"):
        return text
    if not sys.stdout.isatty():
        return text
    if color and color in _COLOR_CODES:
        return f"{_COLOR_CODES['bold']}{_COLOR_CODES[color]}{text}{_COLOR_CODES['reset']}"
    return text


class _Spinner:
    """Simple terminal spinner shown while a stage is running."""

    def __init__(self, prefix: str, *, dynamic: bool) -> None:
        self.prefix = prefix
        self.dynamic = dynamic
        self._stop = Event()
        self._frames = cycle(["|", "/", "-", "\\"])
        self._thread: Thread | None = None

    def start(self) -> None:
        if not self.dynamic:
            return
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.dynamic:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)

    def _run(self) -> None:
        while not self._stop.is_set():
            frame = next(self._frames)
            sys.stdout.write("\r" + self.prefix + " " + frame)
            sys.stdout.flush()
            time.sleep(0.12)


@contextmanager
def _stage(
    stage_key: str,
    step: int,
    total_steps: int,
    message: str,
    *,
    use_color: bool,
    enable_spinner: bool = True,
) -> None:
    """Context manager that shows dynamic progress per stage.

    When `enable_spinner=False`, the caller may use the yielded `update`
    callback to render a sub-progress bar within the stage.
    """
    icon = _STAGE_ICONS.get(stage_key, "[*]")
    color = _STAGE_COLORS.get(stage_key)
    dynamic = sys.stdout.isatty()

    start_bar = _progress_bar(step - 1, total_steps)
    start_text = f"{start_bar} {step}/{total_steps} {icon} {message}"
    start_text_colored = _maybe_color(start_text, color, use_color)

    if dynamic:
        # Print once without newline, then animate spinner.
        sys.stdout.write(start_text_colored)
        sys.stdout.flush()
    else:
        print(start_text_colored, flush=True)

    def update(current: int, total: int, sub_message: str | None = None) -> None:
        """Update sub-progress for long-running loops."""
        if not dynamic:
            return
        sub_bar = _progress_bar(current, total, width=12)
        suffix = f" {sub_bar} {current}/{total}"
        if sub_message:
            suffix += f" {sub_message}"
        line = _maybe_color(start_text + suffix, color, use_color)
        sys.stdout.write("\r" + line + "\033[K")
        sys.stdout.flush()

    spinner = _Spinner(start_text_colored, dynamic=dynamic and enable_spinner)
    spinner.start()
    t0 = time.time()
    try:
        yield update
    finally:
        spinner.stop()
        elapsed = time.time() - t0
        done_bar = _progress_bar(step, total_steps)
        done_text = f"{done_bar} {step}/{total_steps} {icon} {message} done ({elapsed:.1f}s)"
        done_text_colored = _maybe_color(done_text, color, use_color)
        if dynamic:
            # Overwrite the spinner line and clear remainder.
            sys.stdout.write("\r" + done_text_colored + "\033[K\n")
            sys.stdout.flush()
        else:
            print(done_text_colored, flush=True)


@dataclass
class PipelineArtifacts:
    """High-level outputs of a pipeline run."""
    output_path: Path
    selected_features: list[str]


def run_pipeline(cfg: PipelineConfig) -> PipelineArtifacts:
    """Run the full scorecard development flow.

    This function is intentionally linear and mirrors the notebook logic:
      raw data -> clean target -> split -> IV screening -> binning/WOE
      -> selection -> logit fit -> PDO score -> report export.
    """
    use_color = bool(getattr(cfg, "use_color", True))
    if getattr(cfg, "suppress_warnings", True):
        warnings.filterwarnings("ignore")
        pd.options.mode.chained_assignment = None

    step = 0
    total_steps = 8 + (1 if getattr(cfg, "run_eda", True) else 0)

    # 1) Load data and map target to {0,1}.
    step += 1
    with _stage("load", step, total_steps, "Load data & clean target", use_color=use_color):
        df = load_raw_data(cfg)
        df = clean_target(df, cfg)
        if cfg.target_col != "target":
            df = df.rename(columns={cfg.target_col: "target"})

    # 2) EDA (optional).
    if getattr(cfg, "run_eda", True):
        step += 1
        with _stage("eda", step, total_steps, "Run EDA summary & plots", use_color=use_color):
            run_eda(df, cfg)

    # 3) Time split.
    step += 1
    with _stage("split", step, total_steps, "Time split train/valid/oot", use_color=use_color):
        df_model, df_oot = split_by_time(df, cfg)
        train_raw = df_model[df_model["split"] == "train"].copy()
        valid_raw = df_model[df_model["split"] == "valid"].copy()
        test_raw = valid_raw if not valid_raw.empty else df_oot.copy()

    # 4) Coarse IV screening on numerical columns.
    step += 1
    with _stage("iv", step, total_steps, "Coarse IV screening", use_color=use_color, enable_spinner=False) as update:
        drop_cols = {"target", cfg.date_col, "split"} | set(cfg.id_cols)
        numeric_cols = [c for c in df_model.select_dtypes(include="number").columns if c not in drop_cols]

        iv_list = []
        total_cols = len(numeric_cols)
        for i, col in enumerate(numeric_cols, start=1):
            update(i, total_cols)
            iv_val = compute_coarse_iv(train_raw[col], train_raw["target"], bins=cfg.iv_bins)
            if iv_val is not None:
                iv_list.append((col, iv_val))
        df_iv = pd.DataFrame(iv_list, columns=["feature", "iv"]).sort_values("iv", ascending=False)
        iv_keep = df_iv[df_iv["iv"] > cfg.iv_threshold]["feature"].tolist()

    # 5) Supervised binning + WOE/IV per feature.
    step += 1
    with _stage("binning", step, total_steps, "Binning + WOE transform", use_color=use_color, enable_spinner=False) as update:
        edges_map = {}
        woe_tables = {}
        total_feats = len(iv_keep)
        for i, feat in enumerate(iv_keep, start=1):
            update(i, total_feats)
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

    # 6) Correlation pruning + stepwise selection.
    step += 1
    with _stage("selection", step, total_steps, "Correlation pruning + stepwise selection", use_color=use_color):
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

    # 7) Fit statsmodels Logit.
    step += 1
    with _stage("fit", step, total_steps, "Fit statsmodels Logit", use_color=use_color):
        X_train = train_woe[selected].fillna(0)
        y_train = train_raw["target"]
        X_valid = valid_woe[selected].fillna(0)
        y_valid = valid_raw["target"] if not valid_raw.empty else pd.Series(dtype=int)

        test_woe = apply_woe(test_raw, edges_map, woe_map)
        X_test = test_woe[selected].fillna(0)
        y_test = test_raw["target"] if not test_raw.empty else pd.Series(dtype=int)

        sm_model, final_selected = fit_statsmodels_logit(
            X_train,
            y_train,
            regularization=getattr(cfg, "regularization", "none"),
            alpha=getattr(cfg, "reg_alpha", 0.0),
            coef_sign_constraints=getattr(cfg, "coef_sign_constraints", None),
            max_sign_iter=getattr(cfg, "max_sign_iter", 5),
        )
        if final_selected != selected:
            selected = final_selected
            X_train = train_woe[selected].fillna(0)
            X_valid = valid_woe[selected].fillna(0)
            X_test = test_woe[selected].fillna(0)

    # 8) Score transformation + metrics/plots.
    step += 1
    with _stage("score", step, total_steps, "Score scaling & metrics", use_color=use_color):
        factor, offset = score_params(cfg.pdo, cfg.base_score, cfg.base_odds_good_bad)

        train_scores = compute_scores(sm_model, X_train, factor=factor, offset=offset)
        valid_scores = compute_scores(sm_model, X_valid, factor=factor, offset=offset) if not X_valid.empty else pd.Series(dtype=float)
        test_scores = compute_scores(sm_model, X_test, factor=factor, offset=offset)

        train_prob = predict_proba(sm_model, X_train)
        valid_prob = predict_proba(sm_model, X_valid) if not X_valid.empty else pd.Series(dtype=float)
        test_prob = predict_proba(sm_model, X_test)

        train_scored = pd.DataFrame({"target": y_train, "preds0": train_prob, "score": train_scores})
        valid_scored = pd.DataFrame({"target": y_valid, "preds0": valid_prob, "score": valid_scores})
        test_scored = pd.DataFrame({"target": y_test, "preds0": test_prob, "score": test_scores})

        oot_scored = pd.DataFrame()
        if not df_oot.empty and not valid_raw.empty:
            oot_woe = apply_woe(df_oot, edges_map, woe_map)
            X_oot = oot_woe[selected].fillna(0)
            y_oot = df_oot["target"]
            oot_scores = compute_scores(sm_model, X_oot, factor=factor, offset=offset)
            oot_prob = predict_proba(sm_model, X_oot)
            oot_scored = pd.DataFrame({"target": y_oot, "preds0": oot_prob, "score": oot_scores})

        sets_for_metrics: dict[str, pd.DataFrame] = {"train": train_scored}
        if not valid_scored.empty:
            sets_for_metrics["valid"] = valid_scored
        if not oot_scored.empty:
            sets_for_metrics["oot"] = oot_scored
        elif valid_scored.empty and not test_scored.empty:
            sets_for_metrics["oot"] = test_scored

        perf_rows = []
        for set_name, df_set in sets_for_metrics.items():
            if df_set.empty:
                continue
            m = roc_metrics(df_set["target"], df_set["preds0"])
            perf_rows.append({"set": set_name, "auc": m["auc"], "ks": m["ks"], "bad_rate": m["bad_rate"]})
        performance_df = pd.DataFrame(perf_rows, columns=["set", "auc", "ks", "bad_rate"])

        cuts_train_df = threshold_table(train_scored)
        train_cuts = cuts_train_df["threshold"].tolist() if not cuts_train_df.empty else None

        extra_sheets = {
            "performance": performance_df,
            "cuts_train": cuts_train_df,
        }
        if "valid" in sets_for_metrics:
            extra_sheets["cuts_valid"] = threshold_table(valid_scored, cuts=train_cuts)
            extra_sheets["psi_train_to_valid"] = psi_table(train_scored, valid_scored, ["score"])
        if "oot" in sets_for_metrics:
            oot_df_metrics = sets_for_metrics["oot"]
            extra_sheets["cuts_oot"] = threshold_table(oot_df_metrics, cuts=train_cuts)
            extra_sheets["psi_train_to_oot"] = psi_table(train_scored, oot_df_metrics, ["score"])

        if getattr(cfg, "save_plots", True):
            plot_dir = getattr(cfg, "plot_dir", None) or (cfg.output_path.parent / "figures")
            save_standard_plots(sets_for_metrics, plot_dir)

    # 9) Export Excel report.
    step += 1
    with _stage("export", step, total_steps, "Export Excel report", use_color=use_color):
        vif_df = compute_vif(train_woe, selected)
        coefs = sm_model.params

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
        sheets.update(extra_sheets)

        report_artifacts = export_report(cfg, sheets)

    return PipelineArtifacts(output_path=report_artifacts.output_path, selected_features=selected)
