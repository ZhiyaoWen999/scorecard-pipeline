"""WOE/IV computation and transformation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def woe_table(series: pd.Series, y: pd.Series, bin_edges: list[float]) -> pd.DataFrame:
    """Compute good/bad counts, WOE and IV per bin."""
    binned = pd.cut(series, bins=bin_edges, include_lowest=True, duplicates="drop").astype(object)
    tmp = pd.DataFrame({"bin": binned, "y": y})
    tmp.loc[tmp["bin"].isna(), "bin"] = "MISSING"
    grp = tmp.groupby("bin", dropna=False)
    good = grp.apply(lambda g: int((g["y"] == 0).sum()))
    bad = grp.apply(lambda g: int((g["y"] == 1).sum()))
    total_good = good.sum()
    total_bad = bad.sum()
    eps = 1e-6
    woe = np.log((bad / total_bad + eps) / (good / total_good + eps))
    iv_seg = (bad / total_bad - good / total_good) * woe
    return pd.DataFrame({"good": good, "bad": bad, "woe": woe, "iv_seg": iv_seg})


def apply_woe(df: pd.DataFrame, edges_map: dict[str, list[float]], woe_map: dict[str, pd.Series]) -> pd.DataFrame:
    """Apply pre-fitted binning + WOE map to a dataframe."""
    out = pd.DataFrame(index=df.index)
    for feat, edges in edges_map.items():
        binned = pd.cut(df[feat], bins=edges, include_lowest=True, duplicates="drop").astype(object)
        binned = binned.fillna("MISSING")
        out[f"{feat}_woe"] = binned.map(woe_map[feat])
    return out
