"""Vectorized strictly within-hole geochemical & down-hole sequence feature engineering (104 features)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from preprocessing import ASSAY_COLUMNS

EOH_GEOM_FEATURES = ["hole_max_depth", "rel_depth", "dist_from_eoh", "rel_idx"]
CUM_UP_FEATURES = ["fe2o3_cum_up", "mgo_cum_up", "ni_cum_up", "sio2_cum_up"]


def _hole_boundaries(hole_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return start and end (exclusive) indices for each contiguous drillhole block."""
    n = len(hole_codes)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    change = np.flatnonzero(hole_codes[1:] != hole_codes[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    return starts, ends


def _segmented_cumsum_mean(
    values: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    reverse: bool = False,
) -> np.ndarray:
    """Fast NaN-aware cumulative mean within each drillhole (collar -> t or EOH -> t)."""
    arr = values[::-1] if reverse else values
    if reverse:
        n = len(values)
        seg_starts = n - ends[::-1]
        seg_ends = n - starts[::-1]
    else:
        seg_starts = starts
        seg_ends = ends

    valid = ~np.isnan(arr)
    filled = np.where(valid, arr, 0.0).astype(np.float64)
    cs_val = np.cumsum(filled)
    cs_cnt = np.cumsum(valid.astype(np.int64))

    hole_ids = np.repeat(np.arange(len(seg_starts)), seg_ends - seg_starts)
    prev_idx = seg_starts - 1
    base_val = np.where(prev_idx >= 0, cs_val[np.maximum(prev_idx, 0)], 0.0)
    base_cnt = np.where(prev_idx >= 0, cs_cnt[np.maximum(prev_idx, 0)], 0.0)

    seg_val = cs_val - base_val[hole_ids]
    seg_cnt = cs_cnt - base_cnt[hole_ids]

    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(seg_cnt > 0, seg_val / seg_cnt, np.nan).astype(np.float32)

    return out[::-1] if reverse else out


def _segmented_window_mean(
    values: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    lag_start: int,
    lag_end: int,
) -> np.ndarray:
    """Fast NaN-aware window mean over offsets [lag_start, lag_end] inclusive within each hole."""
    n = len(values)
    valid = ~np.isnan(values)
    filled = np.where(valid, values, 0.0).astype(np.float64)

    ps_val = np.empty(n + 1, dtype=np.float64)
    ps_val[0] = 0.0
    np.cumsum(filled, out=ps_val[1:])

    ps_cnt = np.empty(n + 1, dtype=np.int64)
    ps_cnt[0] = 0
    np.cumsum(valid.astype(np.int64), out=ps_cnt[1:])

    lengths = ends - starts
    hole_start_per_row = np.repeat(starts, lengths)
    hole_end_per_row = np.repeat(ends, lengths)

    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(hole_start_per_row, idx + lag_start)
    hi = np.minimum(hole_end_per_row, idx + lag_end + 1)
    hi = np.maximum(lo, hi)

    w_val = ps_val[hi] - ps_val[lo]
    w_cnt = ps_cnt[hi] - ps_cnt[lo]

    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(w_cnt > 0, w_val / w_cnt, np.nan).astype(np.float32)
    return out


def _segmented_shift(
    values: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    offset: int,
) -> np.ndarray:
    """Shift array by `offset` (+1 = next interval down-hole, -1 = previous up-hole) within holes."""
    n = len(values)
    lengths = ends - starts
    hole_start_per_row = np.repeat(starts, lengths)
    hole_end_per_row = np.repeat(ends, lengths)

    target_idx = np.arange(n, dtype=np.int64) + offset
    in_bounds = (target_idx >= hole_start_per_row) & (target_idx < hole_end_per_row)
    safe_idx = np.clip(target_idx, 0, n - 1)
    return np.where(in_bounds, values[safe_idx], np.nan).astype(np.float32)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build 104 strictly within-hole geochemical, ratio, depth, and contextual features.

    Assumes `df` is sorted by `(hole_id, depth_from, depth_to)`.
    Returns `(feature_df, feature_names)` with float32 columns.
    """
    feats: dict[str, np.ndarray] = {}

    # 1. Core cleaned assays (9 elements/oxides)
    for col in ASSAY_COLUMNS:
        feats[col] = df[col].to_numpy(dtype=np.float32, copy=False)

    ni = feats["ni"]
    co = feats["co"]
    fe2o3 = feats["fe2o3"]
    mgo = feats["mgo"]
    al2o3 = feats["al2o3"]
    sio2 = feats["sio2"]
    cao = feats["cao"]

    # 2. Scale-invariant geochemical ratios & published laterite weathering indices (13 features)
    feats["fe2o3_mgo_ratio"] = np.log1p(np.maximum(fe2o3, 0) / (np.maximum(mgo, 0) + 0.1))
    feats["sio2_mgo_ratio"] = np.log1p(np.maximum(sio2, 0) / (np.maximum(mgo, 0) + 0.1))
    feats["fe2o3_sio2_ratio"] = np.log1p(np.maximum(fe2o3, 0) / (np.maximum(sio2, 0) + 0.1))
    feats["al2o3_fe2o3_ratio"] = al2o3 / (fe2o3 + 0.5)
    feats["ni_co_ratio"] = np.log1p(np.maximum(ni, 0) / (np.maximum(co, 0) + 0.005))
    feats["ni_fe2o3_ratio"] = ni / (fe2o3 + 0.5)
    feats["ni_mgo_ratio"] = ni / (mgo + 0.5)
    feats["cao_mgo_ratio"] = cao / (mgo + 0.5)

    al_zero = np.where(np.isnan(al2o3), 0.0, al2o3)
    feats["weathering_idx"] = np.log1p(
        np.maximum(fe2o3 + al_zero, 0) / (np.maximum(mgo + sio2, 0) + 0.1)
    )
    feats["mg_plus_si"] = mgo + sio2
    feats["fe_minus_mgo"] = fe2o3 - mgo

    n_al = al_zero.astype(np.float64) / 101.961
    n_fe = fe2o3.astype(np.float64) / 159.688
    n_si = sio2.astype(np.float64) / 60.084
    n_mg = mgo.astype(np.float64) / 40.304
    denom_umia = n_si + n_mg + n_al + n_fe
    with np.errstate(divide="ignore", invalid="ignore"):
        umia = np.where(
            (denom_umia > 0.0) & (~np.isnan(fe2o3)) & (~np.isnan(sio2)) & (~np.isnan(mgo)),
            100.0 * (n_al + n_fe) / denom_umia,
            np.nan,
        ).astype(np.float32)
        denom_iol = sio2.astype(np.float64) + al_zero.astype(np.float64) + fe2o3.astype(np.float64)
        iol = np.where(
            (denom_iol > 0.0) & (~np.isnan(fe2o3)) & (~np.isnan(sio2)),
            100.0 * (al_zero.astype(np.float64) + fe2o3.astype(np.float64)) / denom_iol,
            np.nan,
        ).astype(np.float32)
    feats["umia"] = umia
    feats["iol"] = iol

    # 3. Depth & interval geometry within each drillhole (6 features)
    depth_from = df["depth_from"].to_numpy(dtype=np.float32)
    depth_to = df["depth_to"].to_numpy(dtype=np.float32)
    depth_mid = 0.5 * (depth_from + depth_to)
    interval_len = np.maximum(depth_to - depth_from, 0.01)

    hole_codes, _ = pd.factorize(df["hole_id"], sort=False)
    starts, ends = _hole_boundaries(hole_codes)
    lengths = ends - starts

    hole_max_depth_per_hole = depth_to[ends - 1]
    hole_max_depth = np.repeat(hole_max_depth_per_hole, lengths).astype(np.float32)
    hole_n_intervals = np.repeat(lengths, lengths).astype(np.float32)
    row_in_hole = np.arange(len(df), dtype=np.float32) - np.repeat(starts, lengths).astype(np.float32)

    feats["depth_mid"] = depth_mid
    feats["interval_len"] = interval_len
    feats["hole_max_depth"] = hole_max_depth
    feats["rel_depth"] = depth_mid / np.maximum(hole_max_depth, 0.1)
    feats["dist_from_eoh"] = np.maximum(hole_max_depth - depth_mid, 0.0)
    feats["rel_idx"] = row_in_hole / np.maximum(hole_n_intervals - 1.0, 1.0)

    # 4. Multi-scale down-hole contextual operators (76 features)
    context_vars = {
        "fe2o3": fe2o3,
        "mgo": mgo,
        "ni": ni,
        "sio2": sio2,
        "co": co,
        "fe2o3_mgo_ratio": feats["fe2o3_mgo_ratio"],
        "umia": umia,
        "iol": iol,
    }

    for name, arr in context_vars.items():
        feats[f"{name}_prev1"] = _segmented_shift(arr, starts, ends, -1)
        feats[f"{name}_next1"] = _segmented_shift(arr, starts, ends, +1)
        feats[f"{name}_roll3"] = _segmented_window_mean(arr, starts, ends, -1, 1)
        feats[f"{name}_roll7"] = _segmented_window_mean(arr, starts, ends, -3, 3)

        above3 = _segmented_window_mean(arr, starts, ends, -3, -1)
        below3 = _segmented_window_mean(arr, starts, ends, 1, 3)
        feats[f"{name}_above3"] = above3
        feats[f"{name}_below3"] = below3
        feats[f"{name}_grad3"] = below3 - above3

        if name in ("fe2o3", "mgo", "ni", "sio2"):
            above6 = _segmented_window_mean(arr, starts, ends, -6, -1)
            below6 = _segmented_window_mean(arr, starts, ends, 1, 6)
            feats[f"{name}_above6"] = above6
            feats[f"{name}_below6"] = below6
            feats[f"{name}_grad6"] = below6 - above6
            feats[f"{name}_cum_down"] = _segmented_cumsum_mean(arr, starts, ends, reverse=False)
            feats[f"{name}_cum_up"] = _segmented_cumsum_mean(arr, starts, ends, reverse=True)

    feature_names = list(feats.keys())
    X = pd.DataFrame(feats, dtype=np.float32)
    return X, feature_names
