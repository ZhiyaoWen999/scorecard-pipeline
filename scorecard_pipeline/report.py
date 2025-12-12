"""Excel report builders.

Each `build_*` function creates one sheet aligned to the template.
`export_report` writes all sheets and applies numeric formatting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import scipy.stats as st

from .config import PipelineConfig
from .metrics import psi


@dataclass
class ReportArtifacts:
    """Output of report export."""
    output_path: Path
    sheets: dict[str, pd.DataFrame]


def _align_to_template(df: pd.DataFrame, template_cols: Sequence[str]) -> pd.DataFrame:
    return df.reindex(columns=list(template_cols))


def _template_columns(cfg: PipelineConfig) -> dict[str, list[str]]:
    xl = pd.ExcelFile(cfg.template_path)
    cols: dict[str, list[str]] = {}
    for name in xl.sheet_names:
        cols[name] = list(pd.read_excel(cfg.template_path, sheet_name=name, nrows=0).columns)
    return cols


def build_basic_sheet(sm_model, y_train: pd.Series, cut_method: str) -> pd.DataFrame:
    """Basic model statistics sheet."""
    def _get_num(attr: str) -> float:
        val = getattr(sm_model, attr, np.nan)
        try:
            return float(val)
        except Exception:
            return np.nan

    rows = [
        {"Stat_index": "AIC", "val": round(_get_num("aic"), 6)},
        {"Stat_index": "BIC", "val": round(_get_num("bic"), 6)},
        {"Stat_index": "Cov_type", "val": getattr(sm_model, "cov_type", "")},
        {"Stat_index": "Cut merhod", "val": cut_method},
        {"Stat_index": "Dep. Variable", "val": "target"},
        {"Stat_index": "Df Model", "val": int(_get_num("df_model")) if not np.isnan(_get_num("df_model")) else np.nan},
        {"Stat_index": "Df Residuals", "val": int(_get_num("df_resid")) if not np.isnan(_get_num("df_resid")) else np.nan},
        {"Stat_index": "LL-Null", "val": round(_get_num("llnull"), 6)},
        {"Stat_index": "Log-Likelihood", "val": round(_get_num("llf"), 6)},
        {"Stat_index": "No. Observations", "val": int(_get_num("nobs")) if not np.isnan(_get_num("nobs")) else np.nan},
        {"Stat_index": "Pseudo R-squ.", "val": round(_get_num("prsquared"), 6)},
        {"Stat_index": "Sample bad rate", "val": round(float(y_train.mean()), 6)},
    ]
    return pd.DataFrame(rows)


def build_summary_sheet(sm_model, train_woe: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Parameter summary sheet, matching the template schema."""
    params = getattr(sm_model, "params", pd.Series(dtype=float))
    bse = getattr(sm_model, "bse", pd.Series(dtype=float))
    tvalues = getattr(sm_model, "tvalues", pd.Series(dtype=float))
    pvalues = getattr(sm_model, "pvalues", pd.Series(dtype=float))
    rows = []
    for para in ["Intercept"] + list(features):
        if para == "Intercept":
            rows.append(
                {
                    "Para": "Intercept",
                    "coef": float(params.get("const", np.nan)),
                    "std_err": float(bse.get("const", np.nan)),
                    "tvalues": float(tvalues.get("const", np.nan)),
                    "pvalues": float(pvalues.get("const", np.nan)),
                    "count": np.nan,
                    "mean": np.nan,
                    "std": np.nan,
                    "min": np.nan,
                    "25%": np.nan,
                    "50%": np.nan,
                    "75%": np.nan,
                    "max": np.nan,
                }
            )
            continue

        desc = train_woe[para].describe(percentiles=[0.25, 0.5, 0.75])
        rows.append(
            {
                "Para": para,
                "coef": float(params.get(para, np.nan)),
                "std_err": float(bse.get(para, np.nan)),
                "tvalues": float(tvalues.get(para, np.nan)),
                "pvalues": float(pvalues.get(para, np.nan)),
                "count": float(desc.get("count", np.nan)),
                "mean": float(desc.get("mean", np.nan)),
                "std": float(desc.get("std", np.nan)),
                "min": float(desc.get("min", np.nan)),
                "25%": float(desc.get("25%", np.nan)),
                "50%": float(desc.get("50%", np.nan)),
                "75%": float(desc.get("75%", np.nan)),
                "max": float(desc.get("max", np.nan)),
            }
        )
    return pd.DataFrame(rows)


def build_iv_sheet(woe_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """IV summary sheet for selected features."""
    rows = []
    for feat, tab in woe_tables.items():
        rows.append({"Para": 0, "Var_name": feat, "IV_sum": float(tab["iv_seg"].sum())})
    return pd.DataFrame(rows).sort_values("IV_sum", ascending=False).reset_index(drop=True)


def build_corr_sheet(train_woe: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Correlation matrix of WOE features used in the model."""
    corr = train_woe[list(features)].corr()
    corr.insert(0, "Stat_index", corr.index)
    return corr.reset_index(drop=True)


def build_model_score_card_sheet(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    edges_map: dict[str, list[float]],
    woe_tables: dict[str, pd.DataFrame],
    coefs: pd.Series,
    factor: float,
) -> pd.DataFrame:
    """Detailed scorecard table per feature/bin.

    For each selected WOE feature:
      - count good/bad in train/test
      - compute WOE, score contribution, PSI
    """
    rows: list[dict[str, Any]] = []
    train_total = len(train_raw)
    train_bad_total = float(train_raw["target"].sum())
    train_good_total = train_total - train_bad_total
    test_total = len(test_raw)
    test_bad_total = float(test_raw["target"].sum())
    test_good_total = test_total - test_bad_total

    for feat_woe in [f for f in coefs.index if f != "const"]:
        base_feat = feat_woe.replace("_woe", "")
        edges = edges_map.get(base_feat)
        table = woe_tables.get(base_feat)
        if edges is None or table is None or base_feat not in train_raw.columns:
            continue
        coef_val = float(coefs[feat_woe])
        grp_num = len(table)

        def _bin_stats(df_in: pd.DataFrame) -> pd.DataFrame:
            """Count samples/bads/goods for each bin label."""
            binned = pd.cut(df_in[base_feat], bins=edges, include_lowest=True, duplicates="drop")
            agg = (
                pd.DataFrame({"bin": binned.astype(object).fillna("MISSING"), "target": df_in["target"]})
                .groupby("bin")["target"]
                .agg(["count", "sum"])
                .rename(columns={"sum": "bad"})
            )
            agg["good"] = agg["count"] - agg["bad"]
            agg["rate"] = agg["bad"] / agg["count"]
            return agg

        train_agg = _bin_stats(train_raw)
        test_agg = _bin_stats(test_raw)

        for idx, bin_label in enumerate(table.index):
            woe_val = float(table.loc[bin_label, "woe"])
            score_contrib = -factor * coef_val * woe_val

            train_cnt = float(train_agg.loc[bin_label, "count"]) if bin_label in train_agg.index else 0.0
            train_bad = float(train_agg.loc[bin_label, "bad"]) if bin_label in train_agg.index else 0.0
            train_good = float(train_agg.loc[bin_label, "good"]) if bin_label in train_agg.index else 0.0
            train_rate = float(train_agg.loc[bin_label, "rate"]) if bin_label in train_agg.index else np.nan

            test_cnt = float(test_agg.loc[bin_label, "count"]) if bin_label in test_agg.index else 0.0
            test_bad = float(test_agg.loc[bin_label, "bad"]) if bin_label in test_agg.index else 0.0

            p = train_cnt / train_total if train_total else 0.0
            q = test_cnt / test_total if test_total else 0.0
            psi_val = (p - q) * np.log((p + 1e-6) / (q + 1e-6)) if (p > 0 or q > 0) else 0.0

            if hasattr(bin_label, "left"):
                bin_min, bin_max = float(bin_label.left), float(bin_label.right)
                bin_range = str(bin_label)
            else:
                bin_min = bin_max = np.nan
                bin_range = str(bin_label)

            rows.append(
                {
                    "Group": idx,
                    "Var_name": base_feat,
                    "Grp_num": grp_num,
                    "Range": bin_range,
                    "Min": bin_min,
                    "Max": bin_max,
                    "Bad_count_train": int(train_bad),
                    "Totall_train": int(train_cnt),
                    "Distribution": round(train_cnt / train_total, 6) if train_total else np.nan,
                    "Bad_distribute": round(train_bad / train_bad_total, 6) if train_bad_total else np.nan,
                    "Good_distribute": round(train_good / train_good_total, 6) if train_good_total else np.nan,
                    "Bad_ratio": round(train_rate, 6) if not np.isnan(train_rate) else np.nan,
                    "Woe": round(woe_val, 6),
                    "Score": round(score_contrib, 6),
                    "Score_adjust": round(score_contrib, 6),
                    "Bad_count_test": int(test_bad),
                    "Totall_test": int(test_cnt),
                    "PSI": round(float(psi_val), 6),
                }
            )

    return pd.DataFrame(rows)


def build_score_group_sheet(train_df: pd.DataFrame, test_df: pd.DataFrame, percentiles: Sequence[int]) -> pd.DataFrame:
    """Score group performance table (deciles by default)."""
    edges = np.unique(np.percentile(train_df["score"], percentiles))
    base_total = len(train_df)
    base_bad_total = float(train_df["target"].sum())
    base_good_total = base_total - base_bad_total
    comp_total = len(test_df)
    comp_bad_total = float(test_df["target"].sum())
    comp_good_total = comp_total - comp_bad_total

    base_bin = pd.cut(train_df["score"], bins=edges, include_lowest=True, duplicates="drop")
    comp_bin = pd.cut(test_df["score"], bins=edges, include_lowest=True, duplicates="drop")

    b_agg = pd.DataFrame({"bin": base_bin, "target": train_df["target"]}).groupby("bin")["target"].agg(["count", "sum"])
    b_agg = b_agg.rename(columns={"sum": "bad"})
    b_agg["good"] = b_agg["count"] - b_agg["bad"]
    b_agg["bad_ratio"] = b_agg["bad"] / b_agg["count"]
    b_agg["bad_distribute"] = b_agg["bad"] / base_bad_total
    b_agg["good_distribute"] = b_agg["good"] / base_good_total
    b_agg["cum_bad_pct"] = b_agg["bad_distribute"].cumsum()
    b_agg["cum_good_pct"] = b_agg["good_distribute"].cumsum()
    b_agg["KS"] = (b_agg["cum_bad_pct"] - b_agg["cum_good_pct"]).abs()
    b_agg["LIFT"] = b_agg["bad_ratio"] / (base_bad_total / base_total)

    t_agg = pd.DataFrame({"bin": comp_bin, "target": test_df["target"]}).groupby("bin")["target"].agg(["count", "sum"])
    t_agg = t_agg.rename(columns={"sum": "bad"})
    t_agg["good"] = t_agg["count"] - t_agg["bad"]
    t_agg["bad_ratio"] = t_agg["bad"] / t_agg["count"]
    t_agg["bad_distribute"] = t_agg["bad"] / comp_bad_total
    t_agg["good_distribute"] = t_agg["good"] / comp_good_total
    t_agg["cum_bad_pct"] = t_agg["bad_distribute"].cumsum()
    t_agg["cum_good_pct"] = t_agg["good_distribute"].cumsum()
    t_agg["KS"] = (t_agg["cum_bad_pct"] - t_agg["cum_good_pct"]).abs()
    t_agg["LIFT"] = t_agg["bad_ratio"] / (comp_bad_total / comp_total)

    base_dist = b_agg["count"] / base_total
    comp_dist = t_agg["count"] / comp_total
    psi_val = psi(base_dist, comp_dist)

    rows = []
    for i, bin_label in enumerate(b_agg.index):
        min_val = float(bin_label.left) if hasattr(bin_label, "left") else np.nan
        max_val = float(bin_label.right) if hasattr(bin_label, "right") else np.nan
        rows.append(
            {
                "Group": i,
                "Min_train": min_val,
                "Max_train": max_val,
                "Bad_count_train": int(b_agg.loc[bin_label, "bad"]),
                "Total_train": int(b_agg.loc[bin_label, "count"]),
                "Bad_ratio_train": round(float(b_agg.loc[bin_label, "bad_ratio"]), 6),
                "Bad_distribute_train": round(float(b_agg.loc[bin_label, "bad_distribute"]), 6),
                "Good_distribute_train": round(float(b_agg.loc[bin_label, "good_distribute"]), 6),
                "Cum_Good_percent_train": round(float(b_agg.loc[bin_label, "cum_good_pct"]), 6),
                "Cum_Bad_percent_train": round(float(b_agg.loc[bin_label, "cum_bad_pct"]), 6),
                "Default_ratio_train": round(float(b_agg.loc[bin_label, "bad_ratio"]), 6),
                "KS_train": round(float(b_agg.loc[bin_label, "KS"]), 6),
                "LIFT_train": round(float(b_agg.loc[bin_label, "LIFT"]), 6),
                "Min_test": min_val,
                "Max_test": max_val,
                "Bad_count_test": int(t_agg.loc[bin_label, "bad"]) if bin_label in t_agg.index else 0,
                "Total_test": int(t_agg.loc[bin_label, "count"]) if bin_label in t_agg.index else 0,
                "Bad_ratio_test": round(float(t_agg.loc[bin_label, "bad_ratio"]), 6) if bin_label in t_agg.index else np.nan,
                "Bad_distribute_test": round(float(t_agg.loc[bin_label, "bad_distribute"]), 6) if bin_label in t_agg.index else np.nan,
                "Good_distribute_test": round(float(t_agg.loc[bin_label, "good_distribute"]), 6) if bin_label in t_agg.index else np.nan,
                "Cum_Good_percent_test": round(float(t_agg.loc[bin_label, "cum_good_pct"]), 6) if bin_label in t_agg.index else np.nan,
                "Cum_Bad_percent_test": round(float(t_agg.loc[bin_label, "cum_bad_pct"]), 6) if bin_label in t_agg.index else np.nan,
                "Default_ratio_test": round(float(t_agg.loc[bin_label, "bad_ratio"]), 6) if bin_label in t_agg.index else np.nan,
                "KS_test": round(float(t_agg.loc[bin_label, "KS"]), 6) if bin_label in t_agg.index else np.nan,
                "LIFT_test": round(float(t_agg.loc[bin_label, "LIFT"]), 6) if bin_label in t_agg.index else np.nan,
                "PSI": round(float(psi_val.get(bin_label, 0)), 6),
            }
        )

    return pd.DataFrame(rows)


def build_ks_curve_sheet(df_scored: pd.DataFrame) -> pd.DataFrame:
    """KS curve raw points for a scored dataset."""
    df_sorted = df_scored.sort_values("preds0", ascending=True).reset_index(drop=True)
    df_sorted["Good_count"] = (df_sorted["target"] == 0).astype(int)
    df_sorted["Bad_count"] = (df_sorted["target"] == 1).astype(int)
    df_sorted["Cum_good_percent"] = df_sorted["Good_count"].cumsum() / df_sorted["Good_count"].sum()
    df_sorted["Cum_bad_percent"] = df_sorted["Bad_count"].cumsum() / df_sorted["Bad_count"].sum()
    df_sorted["KS"] = (df_sorted["Cum_bad_percent"] - df_sorted["Cum_good_percent"]).abs()
    return df_sorted[
        ["target", "preds0", "score", "Good_count", "Bad_count", "Cum_good_percent", "Cum_bad_percent", "KS"]
    ]


def build_normal_distribution_sheet(df_scored: pd.DataFrame, bin_width: int) -> pd.DataFrame:
    """Score distribution + normal fit for plotting/reporting."""
    scores = df_scored["score"].dropna()
    if scores.empty:
        return pd.DataFrame(columns=["index", "Normal", "Frequency", "normal_pdf", "Bad_count"])

    min_edge = bin_width * np.floor(scores.min() / bin_width)
    max_edge = bin_width * np.ceil(scores.max() / bin_width)
    edges = np.arange(min_edge, max_edge + bin_width, bin_width)
    bins = pd.cut(df_scored["score"], bins=edges, include_lowest=True, duplicates="drop")
    freq = bins.value_counts(sort=False)
    bad_count = df_scored.groupby(bins)["target"].sum().reindex(freq.index).fillna(0)

    normal_vals = np.array([iv.left for iv in freq.index])
    mu = float(scores.mean())
    sigma = float(scores.std(ddof=0) or 1.0)
    pdf = st.norm.pdf(normal_vals, mu, sigma)

    return pd.DataFrame(
        {
            "index": range(len(freq)),
            "Normal": normal_vals,
            "Frequency": freq.values.astype(int),
            "normal_pdf": pdf,
            "Bad_count": bad_count.values.astype(int),
        }
    )


def export_report(cfg: PipelineConfig, sheets: dict[str, pd.DataFrame]) -> ReportArtifacts:
    """Write all sheets to Excel and enforce 2-decimal display."""
    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    template_cols = _template_columns(cfg)

    aligned: dict[str, pd.DataFrame] = {}
    def _format_df(df_in: pd.DataFrame) -> pd.DataFrame:
        """Fill numeric NaNs with 0 and round to 2 decimals."""
        df_out = df_in.copy()
        num_cols = df_out.select_dtypes(include="number").columns
        if len(num_cols) > 0:
            # Replace numeric NaNs with 0.00 before rounding/export so Excel shows 0.00.
            df_out[num_cols] = df_out[num_cols].astype(float).fillna(0.0).round(2)

        # Handle mixed object columns (e.g. Basic.val) that contain some numerics.
        for col in df_out.columns:
            if col in num_cols:
                continue
            if df_out[col].dtype == object:
                numeric = pd.to_numeric(df_out[col], errors="coerce")
                mask = numeric.notna()
                if mask.any():
                    df_out.loc[mask, col] = numeric[mask].round(2)
        return df_out

    # 1) Template sheets in template order.
    for name, cols in template_cols.items():
        df = sheets.get(name)
        if df is None:
            df_out = pd.DataFrame(columns=cols)
            df_out = _align_to_template(df_out, cols)
        else:
            if name in {"Corr", "train", "test"}:
                df_out = df.copy()
            else:
                df_out = _align_to_template(df, cols)
        aligned[name] = _format_df(df_out)

    # 2) Extra sheets (not in template) appended afterwards.
    for name, df in sheets.items():
        if name in aligned:
            continue
        if df is None:
            df_out = pd.DataFrame()
        else:
            df_out = df.copy()
        aligned[name] = _format_df(df_out)

    with pd.ExcelWriter(cfg.output_path, engine="openpyxl") as writer:
        for name, df in aligned.items():
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            # Force two-decimal display for all numeric cells, including zeros.
            for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
                for cell in row:
                    val = cell.value
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        cell.number_format = "0.00"

    return ReportArtifacts(output_path=cfg.output_path, sheets=aligned)
