"""Monotonic 1D Viterbi / Dynamic Programming decoder for nickel laterite hard-boundary domaining."""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_monotonic_log_transitions(
    hole_ids: np.ndarray,
    y_true: np.ndarray,
    n_classes: int = 3,
    smoothing: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate initial-state and strictly monotonic transition log-probabilities from training holes.

    Guarantees A[i, j] = -inf for all j < i (forbidding backward stratigraphic reversals).
    """
    n = len(y_true)
    same_hole = np.zeros(n, dtype=bool)
    same_hole[1:] = hole_ids[1:] == hole_ids[:-1]

    start_states = y_true[~same_hole]
    init_counts = np.bincount(start_states, minlength=n_classes).astype(np.float64) + smoothing
    log_init = np.log(init_counts / init_counts.sum())

    trans_counts = np.zeros((n_classes, n_classes), dtype=np.float64)
    prev_y = y_true[:-1][same_hole[1:]]
    curr_y = y_true[1:][same_hole[1:]]
    np.add.at(trans_counts, (prev_y, curr_y), 1.0)

    log_trans = np.full((n_classes, n_classes), -np.inf, dtype=np.float64)
    for i in range(n_classes):
        row = trans_counts[i, i:] + smoothing
        row_probs = row / row.sum()
        log_trans[i, i:] = np.log(row_probs)

    return log_init, log_trans


def compute_prior_scaling_bias(
    y_train: np.ndarray,
    n_classes: int,
    alpha: float = 1.0,
    smoothing: float = 1.0,
) -> np.ndarray:
    """Compute Bourlard & Morgan (1994) scaled-likelihood emission bias `-alpha * log(pi_c)`.

    By default the production pipeline uses raw calibrated log-posteriors (`alpha = 0.0`,
    `class_bias = None`), which empirically outperforms prior-scaled decoding under
    external blind-deposit domain-proportion shift. This helper enables reproducible
    prior-scaling sensitivity diagnostics.
    """
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=n_classes).astype(np.float64) + smoothing
    log_priors = np.log(counts / counts.sum())
    return (-float(alpha) * log_priors).astype(np.float64)


def decode_hole_viterbi(
    log_probs: np.ndarray,
    log_init: np.ndarray,
    log_trans: np.ndarray,
    trans_weight: float = 0.25,
    init_weight: float = 1.0,
    class_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Decode a single drillhole (T x K log-probabilities) using exact monotonic Viterbi DP.

    Parameters
    ----------
    class_bias : np.ndarray | None, default None
        Optional length-K additive emission bias (e.g., `-alpha * log(pi_c)` for
        prior-scaled likelihood sensitivity checks). Unused (`None`) in all default
        training, cross-validation, and blind-evaluation benchmarks.
    """
    T, K = log_probs.shape
    if T == 1:
        scores = log_probs[0] + init_weight * log_init
        if class_bias is not None:
            scores = scores + class_bias
        return np.array([int(np.argmax(scores))], dtype=np.int8)

    dp = np.empty((T, K), dtype=np.float64)
    backptr = np.empty((T, K), dtype=np.int8)

    scaled_trans = trans_weight * log_trans
    emit = log_probs + class_bias[None, :] if class_bias is not None else log_probs

    dp[0] = emit[0] + init_weight * log_init
    backptr[0] = 0

    for t in range(1, T):
        prev_dp = dp[t - 1]
        for j in range(K):
            best_i = 0
            best_val = prev_dp[0] + scaled_trans[0, j]
            for i in range(1, j + 1):
                val = prev_dp[i] + scaled_trans[i, j]
                if val > best_val:
                    best_val = val
                    best_i = i
            dp[t, j] = best_val + emit[t, j]
            backptr[t, j] = best_i

    path = np.empty(T, dtype=np.int8)
    path[T - 1] = int(np.argmax(dp[T - 1]))
    for t in range(T - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]

    return path


def decode_dataset_viterbi(
    hole_ids: np.ndarray,
    probs: np.ndarray,
    log_init: np.ndarray,
    log_trans: np.ndarray,
    trans_weight: float = 0.25,
    init_weight: float = 1.0,
    class_bias: np.ndarray | None = None,
    log_priors: np.ndarray | None = None,
    prior_scale: float = 0.0,
    eps: float = 1e-7,
) -> np.ndarray:
    """Run exact monotonic Viterbi decoding across all drillholes in a sorted dataset.

    Parameters
    ----------
    class_bias : np.ndarray | None, default None
        Optional additive per-class emission offset (unused / `None` in default benchmarks).
    log_priors : np.ndarray | None, default None
        Optional log class priors used when `prior_scale != 0.0` to apply Bourlard & Morgan
        (1994) scaled-likelihood adjustment `-prior_scale * log_priors`.
    prior_scale : float, default 0.0
        Prior-scaling exponent (`0.0` = standard raw-posterior decoding).
    """
    n = len(hole_ids)
    log_probs = np.log(np.clip(probs, eps, 1.0))

    eff_bias = None if class_bias is None else np.asarray(class_bias, dtype=np.float64).copy()
    if log_priors is not None and float(prior_scale) != 0.0:
        p_adj = -float(prior_scale) * np.asarray(log_priors, dtype=np.float64)
        eff_bias = p_adj if eff_bias is None else (eff_bias + p_adj)

    change = np.flatnonzero(hole_ids[1:] != hole_ids[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))

    preds = np.empty(n, dtype=np.int8)
    for s, e in zip(starts, ends):
        preds[s:e] = decode_hole_viterbi(
            log_probs[s:e],
            log_init=log_init,
            log_trans=log_trans,
            trans_weight=trans_weight,
            init_weight=init_weight,
            class_bias=eff_bias,
        )
    return preds


def collapse_to_contacts(
    df: pd.DataFrame,
    domain_col: str = "pred_domain",
) -> pd.DataFrame:
    """Collapse interval predictions into hard-boundary from-to domain tables for 3D implicit modeling."""
    work = df[["hole_id", "depth_from", "depth_to", domain_col]].copy()
    new_seg = (
        (work["hole_id"] != work["hole_id"].shift(1))
        | (work[domain_col] != work[domain_col].shift(1))
    )
    work["seg_id"] = new_seg.cumsum()
    contacts = (
        work.groupby("seg_id", as_index=False)
        .agg(
            hole_id=("hole_id", "first"),
            depth_from=("depth_from", "first"),
            depth_to=("depth_to", "last"),
            domain=(domain_col, "first"),
            n_intervals=("depth_from", "size"),
        )
        .drop(columns=["seg_id"])
    )
    contacts["thickness"] = (contacts["depth_to"] - contacts["depth_from"]).round(3)
    return contacts
