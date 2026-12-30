"""Statistically Rigorous Model Selection & Promotion Gate (Drillhole-Clustered Bootstrap + 1-SE Rule).

Provides:
  1. Vectorized Drillhole-Clustered Bootstrap treating each drillhole as one independent cluster
     (respecting vertical down-hole autocorrelation across composite assay intervals).
  2. Paired Drillhole-Clustered Bootstrap for:
       - Macro-F1, Interval Accuracy, Length-Weighted Accuracy, and Per-Class F1
       - Per-Contact Depth MAE (|pred_depth - true_depth|), Signed Contact Depth Error
         (pred_depth - true_depth, + = deeper), and Contact Detection Rate
  3. Project-Level Diagnostics: median/IQR across deposits, paired Wilcoxon signed-rank test,
     and project-clustered bootstrap respecting lateral inter-hole correlation.
  4. 1-SE Rule + Paired Bootstrap Promotion Gate selecting the smallest (most parsimonious)
     `silver_weight` within 1 clustered SE of maximum Gold LPO-CV Macro-F1 subject to
     strict superiority (95% CI > 0) and physical contact MAE & detection guardrails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def format_boot_p(p: float, n_boot: int) -> str:
    """Format continuity-corrected two-sided bootstrap p-value respecting the 2/(B+1) resolution floor."""
    floor_p = 2.0 / (float(n_boot) + 1.0)
    if p <= floor_p + 1e-12:
        if n_boot >= 10000:
            return "< 0.001"
        return f"<= {floor_p:.4f}" if floor_p >= 0.002 else "<= 0.001"
    if p < 0.001:
        return "< 0.001" if n_boot >= 10000 else "<= 0.001"
    return f"= {p:.3f}"


def _per_hole_confusion(
    inv: np.ndarray,
    n_holes: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Aggregate (n_holes, C, C) confusion matrices where each drillhole is one cluster."""
    cm = np.zeros((n_holes, n_classes, n_classes), dtype=np.float64)
    np.add.at(cm, (inv, y_true, y_pred), 1.0)
    return cm


def _per_hole_weighted_correct(
    inv: np.ndarray,
    n_holes: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate per-hole (correct_meters, total_meters) for length-weighted accuracy bootstrap."""
    tot_m = np.zeros(n_holes, dtype=np.float64)
    cor_m = np.zeros(n_holes, dtype=np.float64)
    np.add.at(tot_m, inv, lengths)
    np.add.at(cor_m, inv, lengths * (y_true == y_pred))
    return cor_m, tot_m


def _metrics_from_cm_batch(
    cm_batch: np.ndarray,
    active_classes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Macro-F1, Accuracy, and Per-Class F1 for batch of confusion matrices (B, C, C)."""
    true_pos = np.diagonal(cm_batch, axis1=1, axis2=2)
    false_pos = cm_batch.sum(axis=1) - true_pos
    false_neg = cm_batch.sum(axis=2) - true_pos
    denom = 2.0 * true_pos + false_pos + false_neg
    f1 = np.divide(2.0 * true_pos, denom, out=np.zeros_like(true_pos), where=denom > 0)

    if active_classes is not None and len(active_classes) > 0:
        macro_f1 = f1[:, active_classes].mean(axis=1)
    else:
        macro_f1 = f1.mean(axis=1)

    total = cm_batch.sum(axis=(1, 2))
    acc = np.divide(true_pos.sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
    return macro_f1, acc, f1


def _two_sided_boot_p(deltas: np.ndarray) -> float:
    """Continuity-corrected two-sided bootstrap p-value (Phipson & Smyth, 2010)."""
    n_b = len(deltas)
    n_le = int(np.sum(deltas <= 0.0))
    n_ge = int(np.sum(deltas >= 0.0))
    p = 2.0 * (min(n_le, n_ge) + 1.0) / (n_b + 1.0)
    return float(min(p, 1.0))


def _sample_multinomial_weights(
    n_clusters: int,
    n_boot: int,
    rng: np.random.Generator,
    chunk_size: int = 250,
):
    """Yield (chunk_b, n_clusters) float64 bootstrap cluster-count matrices using fast C bincount."""
    remaining = n_boot
    while remaining > 0:
        b = min(chunk_size, remaining)
        idx = rng.integers(0, n_clusters, size=(b, n_clusters))
        w = np.empty((b, n_clusters), dtype=np.float64)
        for r in range(b):
            w[r] = np.bincount(idx[r], minlength=n_clusters)
        yield w
        remaining -= b


def hole_bootstrap_macro_f1(
    hole_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = 42,
    lengths: np.ndarray | None = None,
) -> dict:
    """Single-model drillhole-clustered bootstrap for point estimate, SE, and 95% CI."""
    _, inv = np.unique(hole_ids, return_inverse=True)
    n_h = int(inv.max()) + 1 if len(inv) else 0
    active_classes = np.unique(y_true)

    cm = _per_hole_confusion(inv, n_h, y_true, y_pred, n_classes)
    cm_flat = cm.reshape(n_h, n_classes * n_classes)

    pt_cm = cm.sum(axis=0, keepdims=True)
    pt_mf1, pt_acc, pt_f1 = _metrics_from_cm_batch(pt_cm, active_classes)

    has_len = lengths is not None
    if has_len:
        cor_m, tot_m = _per_hole_weighted_correct(inv, n_h, y_true, y_pred, lengths)
        pt_lw = float(cor_m.sum() / max(tot_m.sum(), 1e-12))
        boot_lw = np.empty(n_boot, dtype=np.float64)

    boot_mf1 = np.empty(n_boot, dtype=np.float64)
    boot_acc = np.empty(n_boot, dtype=np.float64)
    rng = np.random.default_rng(seed)

    pos = 0
    for W in _sample_multinomial_weights(n_h, n_boot, rng):
        b = len(W)
        cm_b = (W @ cm_flat).reshape(b, n_classes, n_classes)
        mf1_b, acc_b, _ = _metrics_from_cm_batch(cm_b, active_classes)
        boot_mf1[pos : pos + b] = mf1_b
        boot_acc[pos : pos + b] = acc_b
        if has_len:
            boot_lw[pos : pos + b] = (W @ cor_m) / np.maximum(W @ tot_m, 1e-12)
        pos += b

    out = {
        "n_holes": n_h,
        "n_boot": n_boot,
        "macro_f1": float(pt_mf1[0]),
        "macro_f1_boot_mean": float(boot_mf1.mean()),
        "macro_f1_se": float(boot_mf1.std(ddof=1)),
        "macro_f1_ci95": [float(np.percentile(boot_mf1, 2.5)), float(np.percentile(boot_mf1, 97.5))],
        "accuracy": float(pt_acc[0]),
        "accuracy_se": float(boot_acc.std(ddof=1)),
        "accuracy_ci95": [float(np.percentile(boot_acc, 2.5)), float(np.percentile(boot_acc, 97.5))],
        "per_class_f1": [float(v) for v in pt_f1[0]],
    }
    if has_len:
        out["len_weighted_acc"] = pt_lw
        out["len_weighted_acc_ci95"] = [float(np.percentile(boot_lw, 2.5)), float(np.percentile(boot_lw, 97.5))]
    return out


def paired_hole_bootstrap(
    hole_ids: np.ndarray,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = 42,
    lengths: np.ndarray | None = None,
    domain_order: list[str] | None = None,
) -> dict:
    """Paired drillhole-clustered bootstrap comparing candidate vs. baseline on identical resampled holes."""
    _, inv = np.unique(hole_ids, return_inverse=True)
    n_h = int(inv.max()) + 1 if len(inv) else 0
    active_classes = np.unique(y_true)

    cm_base = _per_hole_confusion(inv, n_h, y_true, pred_base, n_classes)
    cm_cand = _per_hole_confusion(inv, n_h, y_true, pred_cand, n_classes)
    cm_base_flat = cm_base.reshape(n_h, n_classes * n_classes)
    cm_cand_flat = cm_cand.reshape(n_h, n_classes * n_classes)

    pt_b_mf1, pt_b_acc, pt_b_f1 = _metrics_from_cm_batch(cm_base.sum(axis=0, keepdims=True), active_classes)
    pt_c_mf1, pt_c_acc, pt_c_f1 = _metrics_from_cm_batch(cm_cand.sum(axis=0, keepdims=True), active_classes)

    has_len = lengths is not None
    if has_len:
        cor_b, tot_m = _per_hole_weighted_correct(inv, n_h, y_true, pred_base, lengths)
        cor_c, _ = _per_hole_weighted_correct(inv, n_h, y_true, pred_cand, lengths)
        pt_b_lw = float(cor_b.sum() / max(tot_m.sum(), 1e-12))
        pt_c_lw = float(cor_c.sum() / max(tot_m.sum(), 1e-12))
        d_lw = np.empty(n_boot, dtype=np.float64)
        c_lw_arr = np.empty(n_boot, dtype=np.float64)
        b_lw_arr = np.empty(n_boot, dtype=np.float64)

    d_mf1 = np.empty(n_boot, dtype=np.float64)
    d_acc = np.empty(n_boot, dtype=np.float64)
    c_mf1_arr = np.empty(n_boot, dtype=np.float64)
    b_mf1_arr = np.empty(n_boot, dtype=np.float64)
    c_acc_arr = np.empty(n_boot, dtype=np.float64)
    b_acc_arr = np.empty(n_boot, dtype=np.float64)
    d_cls_f1 = np.empty((n_boot, n_classes), dtype=np.float64)

    rng = np.random.default_rng(seed)
    pos = 0
    for W in _sample_multinomial_weights(n_h, n_boot, rng):
        b = len(W)
        cmb = (W @ cm_base_flat).reshape(b, n_classes, n_classes)
        cmc = (W @ cm_cand_flat).reshape(b, n_classes, n_classes)
        bmf1, bacc, bf1 = _metrics_from_cm_batch(cmb, active_classes)
        cmf1, cacc, cf1 = _metrics_from_cm_batch(cmc, active_classes)
        b_mf1_arr[pos : pos + b] = bmf1
        c_mf1_arr[pos : pos + b] = cmf1
        d_mf1[pos : pos + b] = cmf1 - bmf1
        b_acc_arr[pos : pos + b] = bacc
        c_acc_arr[pos : pos + b] = cacc
        d_acc[pos : pos + b] = cacc - bacc
        d_cls_f1[pos : pos + b] = cf1 - bf1
        if has_len:
            denom_m = np.maximum(W @ tot_m, 1e-12)
            blw = (W @ cor_b) / denom_m
            clw = (W @ cor_c) / denom_m
            b_lw_arr[pos : pos + b] = blw
            c_lw_arr[pos : pos + b] = clw
            d_lw[pos : pos + b] = clw - blw
        pos += b

    per_class = {}
    for c in range(n_classes):
        cname = domain_order[c] if domain_order is not None else str(c)
        dc = d_cls_f1[:, c]
        per_class[cname] = {
            "base": float(pt_b_f1[0, c]),
            "cand": float(pt_c_f1[0, c]),
            "delta": float(pt_c_f1[0, c] - pt_b_f1[0, c]),
            "delta_ci95": [float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5))],
            "p_value": round(_two_sided_boot_p(dc), 5),
        }

    res = {
        "n_holes": n_h,
        "n_boot": n_boot,
        "base_macro_f1": float(pt_b_mf1[0]),
        "base_macro_f1_ci95": [float(np.percentile(b_mf1_arr, 2.5)), float(np.percentile(b_mf1_arr, 97.5))],
        "cand_macro_f1": float(pt_c_mf1[0]),
        "cand_macro_f1_se": float(c_mf1_arr.std(ddof=1)),
        "cand_macro_f1_ci95": [float(np.percentile(c_mf1_arr, 2.5)), float(np.percentile(c_mf1_arr, 97.5))],
        "delta_macro_f1": float(pt_c_mf1[0] - pt_b_mf1[0]),
        "delta_mean": float(d_mf1.mean()),
        "delta_ci95": [float(np.percentile(d_mf1, 2.5)), float(np.percentile(d_mf1, 97.5))],
        "p_value": round(_two_sided_boot_p(d_mf1), 5),
        "base_accuracy": float(pt_b_acc[0]),
        "base_accuracy_ci95": [float(np.percentile(b_acc_arr, 2.5)), float(np.percentile(b_acc_arr, 97.5))],
        "cand_accuracy": float(pt_c_acc[0]),
        "cand_accuracy_ci95": [float(np.percentile(c_acc_arr, 2.5)), float(np.percentile(c_acc_arr, 97.5))],
        "delta_accuracy": float(pt_c_acc[0] - pt_b_acc[0]),
        "delta_accuracy_ci95": [float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))],
        "accuracy_p_value": round(_two_sided_boot_p(d_acc), 5),
        "per_class_f1": per_class,
    }
    if has_len:
        res["base_len_weighted_acc"] = pt_b_lw
        res["base_len_weighted_acc_ci95"] = [float(np.percentile(b_lw_arr, 2.5)), float(np.percentile(b_lw_arr, 97.5))]
        res["cand_len_weighted_acc"] = pt_c_lw
        res["cand_len_weighted_acc_ci95"] = [float(np.percentile(c_lw_arr, 2.5)), float(np.percentile(c_lw_arr, 97.5))]
        res["delta_len_weighted_acc"] = float(pt_c_lw - pt_b_lw)
        res["delta_len_weighted_acc_ci95"] = [float(np.percentile(d_lw, 2.5)), float(np.percentile(d_lw, 97.5))]
        res["len_weighted_acc_p_value"] = round(_two_sided_boot_p(d_lw), 5)
    return res


def extract_contact_depths(
    df_sub: pd.DataFrame,
    col: str,
    upper_cls: int,
    lower_cls: int,
) -> pd.Series:
    """Return Series(index=hole_id, value=contact_depth_to) for holes containing BOTH upper & lower class."""
    has_u = df_sub.loc[df_sub[col] == upper_cls].groupby("hole_id")["depth_to"].max()
    has_l = df_sub.loc[df_sub[col] == lower_cls, "hole_id"].unique()
    return has_u.loc[has_u.index.isin(has_l)]


def paired_contact_bootstrap(
    hole_ids: np.ndarray,
    depth_to: np.ndarray,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    domain_order: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict]:
    """Paired drillhole-clustered bootstrap for every adjacent domain contact MAE & detection rate."""
    df = pd.DataFrame({
        "hole_id": hole_ids,
        "depth_to": depth_to,
        "y_true": y_true,
        "pred_base": pred_base,
        "pred_cand": pred_cand,
    })

    results: dict[str, dict] = {}
    n_cls = len(domain_order)

    for i in range(n_cls - 1):
        cname = f"{domain_order[i]}_{domain_order[i + 1]}_contact"
        tc = extract_contact_depths(df, "y_true", i, i + 1)
        bc = extract_contact_depths(df, "pred_base", i, i + 1)
        cc = extract_contact_depths(df, "pred_cand", i, i + 1)

        n_true = len(tc)
        base_matched = tc.index.intersection(bc.index)
        cand_matched = tc.index.intersection(cc.index)
        both_matched = base_matched.intersection(cand_matched)

        base_all_ae = np.abs(bc.loc[base_matched] - tc.loc[base_matched]).to_numpy(dtype=np.float64)
        cand_all_ae = np.abs(cc.loc[cand_matched] - tc.loc[cand_matched]).to_numpy(dtype=np.float64)

        if len(both_matched) < 5 or n_true < 5:
            results[cname] = {
                "n_true_contacts": int(n_true),
                "n_base_matched": int(len(base_matched)),
                "n_cand_matched": int(len(cand_matched)),
                "n_paired_holes": int(len(both_matched)),
                "base_mae_m": float(np.mean(base_all_ae)) if len(base_all_ae) else float("nan"),
                "cand_mae_m": float(np.mean(cand_all_ae)) if len(cand_all_ae) else float("nan"),
                "paired_base_mae_m": float(np.mean(base_all_ae)) if len(base_all_ae) else float("nan"),
                "paired_base_mae_ci95": [float("nan"), float("nan")],
                "paired_cand_mae_m": float(np.mean(cand_all_ae)) if len(cand_all_ae) else float("nan"),
                "paired_cand_mae_ci95": [float("nan"), float("nan")],
                "delta_mae_m": float("nan"),
                "delta_mae_ci95": [float("nan"), float("nan")],
                "mae_p_value": 1.0,
                "base_within_1m_pct": float(np.mean(base_all_ae <= 1.001) * 100.0) if len(base_all_ae) else float("nan"),
                "cand_within_1m_pct": float(np.mean(cand_all_ae <= 1.001) * 100.0) if len(cand_all_ae) else float("nan"),
                "base_detection_rate": float(len(base_matched) / max(n_true, 1)),
                "cand_detection_rate": float(len(cand_matched) / max(n_true, 1)),
                "delta_det_rate": float((len(cand_matched) - len(base_matched)) / max(n_true, 1)),
                "delta_det_ci95": [0.0, 0.0],
            }
            continue

        ae_b = np.abs(bc.loc[both_matched] - tc.loc[both_matched]).to_numpy(dtype=np.float64)
        ae_c = np.abs(cc.loc[both_matched] - tc.loc[both_matched]).to_numpy(dtype=np.float64)
        diff_ae = ae_c - ae_b
        n_pair = len(diff_ae)

        rng = np.random.default_rng(seed + i * 17)
        boot_dmae = np.empty(n_boot, dtype=np.float64)
        boot_bmae = np.empty(n_boot, dtype=np.float64)
        boot_cmae = np.empty(n_boot, dtype=np.float64)
        pos = 0
        for W in _sample_multinomial_weights(n_pair, n_boot, rng):
            b = len(W)
            boot_dmae[pos : pos + b] = (W @ diff_ae) / n_pair
            boot_bmae[pos : pos + b] = (W @ ae_b) / n_pair
            boot_cmae[pos : pos + b] = (W @ ae_c) / n_pair
            pos += b

        det_b = tc.index.isin(base_matched).astype(np.float64)
        det_c = tc.index.isin(cand_matched).astype(np.float64)
        diff_det = det_c - det_b
        rng_det = np.random.default_rng(seed + 1000 + i * 17)
        boot_ddet = np.empty(n_boot, dtype=np.float64)
        pos = 0
        for W in _sample_multinomial_weights(n_true, n_boot, rng_det):
            b = len(W)
            boot_ddet[pos : pos + b] = (W @ diff_det) / n_true
            pos += b

        results[cname] = {
            "n_true_contacts": int(n_true),
            "n_base_matched": int(len(base_matched)),
            "n_cand_matched": int(len(cand_matched)),
            "n_paired_holes": int(n_pair),
            "base_mae_m": round(float(np.mean(base_all_ae)), 4),
            "cand_mae_m": round(float(np.mean(cand_all_ae)), 4),
            "paired_base_mae_m": round(float(ae_b.mean()), 4),
            "paired_base_mae_ci95": [round(float(np.percentile(boot_bmae, 2.5)), 4), round(float(np.percentile(boot_bmae, 97.5)), 4)],
            "paired_cand_mae_m": round(float(ae_c.mean()), 4),
            "paired_cand_mae_ci95": [round(float(np.percentile(boot_cmae, 2.5)), 4), round(float(np.percentile(boot_cmae, 97.5)), 4)],
            "delta_mae_m": round(float(diff_ae.mean()), 4),
            "delta_mae_ci95": [round(float(np.percentile(boot_dmae, 2.5)), 4), round(float(np.percentile(boot_dmae, 97.5)), 4)],
            "mae_p_value": round(_two_sided_boot_p(boot_dmae), 5),
            "base_within_1m_pct": round(float(np.mean(base_all_ae <= 1.001) * 100.0), 2),
            "cand_within_1m_pct": round(float(np.mean(cand_all_ae <= 1.001) * 100.0), 2),
            "base_detection_rate": round(float(det_b.mean()), 4),
            "cand_detection_rate": round(float(det_c.mean()), 4),
            "delta_det_rate": round(float(diff_det.mean()), 4),
            "delta_det_ci95": [round(float(np.percentile(boot_ddet, 2.5)), 4), round(float(np.percentile(boot_ddet, 97.5)), 4)],
        }

    return results


def paired_signed_contact_errors(
    hole_ids: np.ndarray,
    depth_to: np.ndarray,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    domain_order: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict]:
    """Compute signed contact depth errors (`pred_depth - manual_depth`, + = deeper) & paired bootstrap."""
    df = pd.DataFrame({
        "hole_id": hole_ids,
        "depth_to": depth_to,
        "y_true": y_true,
        "pred_base": pred_base,
        "pred_cand": pred_cand,
    })

    out = {}
    for i in range(len(domain_order) - 1):
        cname = f"{domain_order[i]}_{domain_order[i + 1]}_contact"
        tc = extract_contact_depths(df, "y_true", i, i + 1)
        bc = extract_contact_depths(df, "pred_base", i, i + 1)
        cc = extract_contact_depths(df, "pred_cand", i, i + 1)

        base_m = tc.index.intersection(bc.index)
        cand_m = tc.index.intersection(cc.index)
        both_m = base_m.intersection(cand_m)

        if len(both_m) < 5:
            out[cname] = {
                "n_true_contacts": int(len(tc)),
                "n_paired_holes": int(len(both_m)),
                "paired_base_mean_signed_m": float("nan"),
                "paired_cand_mean_signed_m": float("nan"),
                "paired_delta_mean_signed_m": float("nan"),
                "paired_delta_mean_ci95": [float("nan"), float("nan")],
                "p_value": 1.0,
                "p_fmt": "= 1.000",
            }
            continue

        se_b = (bc.loc[both_m] - tc.loc[both_m]).to_numpy(dtype=np.float64)
        se_c = (cc.loc[both_m] - tc.loc[both_m]).to_numpy(dtype=np.float64)
        diff_se = se_c - se_b
        n_pair = len(diff_se)

        rng = np.random.default_rng(seed + i * 31)
        boot_b = np.empty(n_boot, dtype=np.float64)
        boot_c = np.empty(n_boot, dtype=np.float64)
        boot_d = np.empty(n_boot, dtype=np.float64)
        pos = 0
        for W in _sample_multinomial_weights(n_pair, n_boot, rng):
            b = len(W)
            boot_b[pos : pos + b] = (W @ se_b) / n_pair
            boot_c[pos : pos + b] = (W @ se_c) / n_pair
            boot_d[pos : pos + b] = (W @ diff_se) / n_pair
            pos += b

        p_val = _two_sided_boot_p(boot_d)
        out[cname] = {
            "n_true_contacts": int(len(tc)),
            "n_base_matched": int(len(base_m)),
            "n_cand_matched": int(len(cand_m)),
            "n_paired_holes": int(n_pair),
            "paired_base_mean_signed_m": round(float(se_b.mean()), 4),
            "paired_base_mean_ci95": [round(float(np.percentile(boot_b, 2.5)), 4), round(float(np.percentile(boot_b, 97.5)), 4)],
            "paired_base_median_signed_m": round(float(np.median(se_b)), 4),
            "paired_cand_mean_signed_m": round(float(se_c.mean()), 4),
            "paired_cand_mean_ci95": [round(float(np.percentile(boot_c, 2.5)), 4), round(float(np.percentile(boot_c, 97.5)), 4)],
            "paired_cand_median_signed_m": round(float(np.median(se_c)), 4),
            "paired_delta_mean_signed_m": round(float(diff_se.mean()), 4),
            "paired_delta_mean_ci95": [round(float(np.percentile(boot_d, 2.5)), 4), round(float(np.percentile(boot_d, 97.5)), 4)],
            "paired_delta_median_signed_m": round(float(np.median(se_c) - np.median(se_b)), 4),
            "paired_pct_cand_deeper": round(float(np.mean(diff_se > 1e-6) * 100.0), 2),
            "paired_pct_equal": round(float(np.mean(np.abs(diff_se) <= 1e-6) * 100.0), 2),
            "paired_pct_cand_shallower": round(float(np.mean(diff_se < -1e-6) * 100.0), 2),
            "p_value": round(p_val, 5),
            "p_fmt": format_boot_p(p_val, n_boot),
        }

    return out


def project_level_comparison(
    projects: np.ndarray,
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    n_classes: int,
    n_boot: int = 2000,
    seed: int = 42,
    min_rows: int = 100,
) -> dict:
    """Compute project-level median/IQR, paired Wilcoxon signed-rank test, and project-clustered bootstrap."""
    proj_s = pd.Series(projects)
    uniq_p, inv_p = np.unique(proj_s.astype(str).to_numpy(), return_inverse=True)
    n_p_all = len(uniq_p)
    active_all = np.unique(y_true)

    cm_b_proj = _per_hole_confusion(inv_p, n_p_all, y_true, pred_base, n_classes)
    cm_c_proj = _per_hole_confusion(inv_p, n_p_all, y_true, pred_cand, n_classes)
    cm_b_flat = cm_b_proj.reshape(n_p_all, n_classes * n_classes)
    cm_c_flat = cm_c_proj.reshape(n_p_all, n_classes * n_classes)

    per_proj_rows = []
    for idx_p, pname in enumerate(uniq_p):
        m = inv_p == idx_p
        n_rows_p = int(m.sum())
        act_p = np.unique(y_true[m])
        fb, ab, _ = _metrics_from_cm_batch(cm_b_proj[idx_p : idx_p + 1], act_p)
        fc, ac, _ = _metrics_from_cm_batch(cm_c_proj[idx_p : idx_p + 1], act_p)
        per_proj_rows.append({
            "project": str(pname),
            "n_rows": n_rows_p,
            "base_macro_f1": float(fb[0]),
            "cand_macro_f1": float(fc[0]),
            "delta_macro_f1": float(fc[0] - fb[0]),
            "base_acc": float(ab[0]),
            "cand_acc": float(ac[0]),
            "delta_acc": float(ac[0] - ab[0]),
        })

    pdf_all = pd.DataFrame(per_proj_rows)
    pdf = pdf_all[pdf_all["n_rows"] >= min_rows].reset_index(drop=True)
    if len(pdf) == 0:
        pdf = pdf_all

    deltas_p = pdf["delta_macro_f1"].to_numpy(dtype=np.float64)
    n_eval = int(len(pdf))
    n_imp = int((deltas_p > 0.0).sum())
    n_tie = int((deltas_p == 0.0).sum())
    n_wrs = int((deltas_p < 0.0).sum())

    nonzero = deltas_p[np.abs(deltas_p) > 1e-12]
    if len(nonzero) >= 5:
        w_res = wilcoxon(nonzero, alternative="two-sided")
        wilcox_stat = float(w_res.statistic)
        wilcox_p = float(w_res.pvalue)
    else:
        wilcox_stat = float("nan")
        wilcox_p = float("nan")

    pt_b_mf1, pt_b_acc, _ = _metrics_from_cm_batch(cm_b_proj.sum(axis=0, keepdims=True), active_all)
    pt_c_mf1, pt_c_acc, _ = _metrics_from_cm_batch(cm_c_proj.sum(axis=0, keepdims=True), active_all)
    boot_dmf1 = np.empty(n_boot, dtype=np.float64)
    boot_dacc = np.empty(n_boot, dtype=np.float64)
    rng = np.random.default_rng(seed + 777)
    pos = 0
    for W in _sample_multinomial_weights(n_p_all, n_boot, rng):
        b = len(W)
        cmb = (W @ cm_b_flat).reshape(b, n_classes, n_classes)
        cmc = (W @ cm_c_flat).reshape(b, n_classes, n_classes)
        bmf1, bacc, _ = _metrics_from_cm_batch(cmb, active_all)
        cmf1, cacc, _ = _metrics_from_cm_batch(cmc, active_all)
        boot_dmf1[pos : pos + b] = cmf1 - bmf1
        boot_dacc[pos : pos + b] = cacc - bacc
        pos += b

    p_proj_boot = _two_sided_boot_p(boot_dmf1)

    return {
        "n_projects_total": int(n_p_all),
        "n_projects_evaluated_ge_min_rows": n_eval,
        "min_rows_threshold": int(min_rows),
        "projects_improved": f"{n_imp}/{n_eval}",
        "projects_improved_n": n_imp,
        "projects_tied_n": n_tie,
        "projects_worsened_n": n_wrs,
        "base_macro_f1_median": round(float(pdf["base_macro_f1"].median()), 4),
        "base_macro_f1_iqr": [round(float(pdf["base_macro_f1"].quantile(0.25)), 4), round(float(pdf["base_macro_f1"].quantile(0.75)), 4)],
        "cand_macro_f1_median": round(float(pdf["cand_macro_f1"].median()), 4),
        "cand_macro_f1_iqr": [round(float(pdf["cand_macro_f1"].quantile(0.25)), 4), round(float(pdf["cand_macro_f1"].quantile(0.75)), 4)],
        "delta_macro_f1_median": round(float(np.median(deltas_p)), 4),
        "delta_macro_f1_iqr": [round(float(np.percentile(deltas_p, 25)), 4), round(float(np.percentile(deltas_p, 75)), 4)],
        "wilcoxon_statistic": None if np.isnan(wilcox_stat) else round(wilcox_stat, 3),
        "wilcoxon_p_value": None if np.isnan(wilcox_p) else round(wilcox_p, 6),
        "project_cluster_bootstrap": {
            "n_projects": int(n_p_all),
            "n_boot": int(n_boot),
            "delta_macro_f1": round(float(pt_c_mf1[0] - pt_b_mf1[0]), 5),
            "delta_macro_f1_ci95": [round(float(np.percentile(boot_dmf1, 2.5)), 5), round(float(np.percentile(boot_dmf1, 97.5)), 5)],
            "delta_macro_f1_p_value": round(p_proj_boot, 5),
            "delta_macro_f1_p_fmt": format_boot_p(p_proj_boot, n_boot),
            "delta_accuracy": round(float(pt_c_acc[0] - pt_b_acc[0]), 5),
            "delta_accuracy_ci95": [round(float(np.percentile(boot_dacc, 2.5)), 5), round(float(np.percentile(boot_dacc, 97.5)), 5)],
        },
    }


def select_and_gate_silver_weight(
    oof_df: pd.DataFrame,
    silver_weights: list[float],
    domain_order: list[str],
    contact_mae_guardrail_m: float = 0.10,
    detection_drop_guardrail: float = -0.02,
    n_boot: int = 2000,
    seed: int = 42,
    eval_mode: str = "all",
) -> dict:
    """Apply the 1-SE Rule + Paired Drillhole-Clustered Bootstrap Promotion Gate on Gold LPO-CV OOF."""
    weights_sorted = sorted(float(w) for w in silver_weights)
    if 0.0 not in weights_sorted:
        raise ValueError("silver_weights must include 0.0 (gold-only baseline).")

    if eval_mode == "clean":
        eval_df = oof_df[oof_df["clean_mask"].astype(bool)].reset_index(drop=True)
    elif eval_mode == "all":
        eval_df = oof_df.reset_index(drop=True)
    else:
        raise ValueError(f"Unknown eval_mode: {eval_mode}")

    hole_ids = eval_df["hole_id"].to_numpy()
    projects = eval_df["project_prefix"].to_numpy()
    depth_to = eval_df["depth_to"].to_numpy(dtype=np.float64)
    y_true = eval_df["y_true"].to_numpy(dtype=np.int8)
    n_classes = len(domain_order)
    pred_base = eval_df["pred_sw0.0"].to_numpy(dtype=np.int8)

    per_sw_stats: dict[float, dict] = {}
    for sw in weights_sorted:
        pred_sw = eval_df[f"pred_sw{sw}"].to_numpy(dtype=np.int8)
        per_sw_stats[sw] = hole_bootstrap_macro_f1(
            hole_ids=hole_ids,
            y_true=y_true,
            y_pred=pred_sw,
            n_classes=n_classes,
            n_boot=n_boot,
            seed=seed,
        )

    sw_max = max(weights_sorted, key=lambda w: per_sw_stats[w]["macro_f1"])
    max_f1 = per_sw_stats[sw_max]["macro_f1"]
    se_max = per_sw_stats[sw_max]["macro_f1_se"]
    one_se_threshold = max_f1 - 1.0 * se_max

    within_1se = [w for w in weights_sorted if per_sw_stats[w]["macro_f1"] >= one_se_threshold]
    one_se_sw = within_1se[0]

    paired_by_sw: dict[str, dict] = {}
    for sw in weights_sorted:
        if sw == 0.0:
            continue
        pred_cand = eval_df[f"pred_sw{sw}"].to_numpy(dtype=np.int8)
        boot_f1 = paired_hole_bootstrap(
            hole_ids=hole_ids,
            y_true=y_true,
            pred_base=pred_base,
            pred_cand=pred_cand,
            n_classes=n_classes,
            n_boot=n_boot,
            seed=seed,
            domain_order=domain_order,
        )
        boot_f1["p_fmt"] = format_boot_p(boot_f1["p_value"], n_boot)
        boot_f1["accuracy_p_fmt"] = format_boot_p(boot_f1["accuracy_p_value"], n_boot)
        for cname in boot_f1["per_class_f1"]:
            boot_f1["per_class_f1"][cname]["p_fmt"] = format_boot_p(boot_f1["per_class_f1"][cname]["p_value"], n_boot)

        contact_boots = paired_contact_bootstrap(
            hole_ids=hole_ids,
            depth_to=depth_to,
            y_true=y_true,
            pred_base=pred_base,
            pred_cand=pred_cand,
            domain_order=domain_order,
            n_boot=n_boot,
            seed=seed,
        )
        for ck in contact_boots:
            contact_boots[ck]["mae_p_fmt"] = format_boot_p(contact_boots[ck]["mae_p_value"], n_boot)

        proj_stats = project_level_comparison(
            projects=projects,
            y_true=y_true,
            pred_base=pred_base,
            pred_cand=pred_cand,
            n_classes=n_classes,
            n_boot=n_boot,
            seed=seed,
            min_rows=100,
        )

        sup_ok = bool(boot_f1["delta_ci95"][0] > 0.0)
        mae_checks = {
            k: (np.isnan(v["delta_mae_ci95"][1]) or (v["delta_mae_ci95"][1] <= contact_mae_guardrail_m))
            for k, v in contact_boots.items()
        }
        det_checks = {
            k: (v["delta_det_ci95"][0] >= detection_drop_guardrail)
            for k, v in contact_boots.items()
        }
        contact_mae_ok = all(mae_checks.values())
        contact_det_ok = all(det_checks.values())

        paired_by_sw[str(sw)] = {
            "silver_weight": sw,
            "boot_f1": boot_f1,
            "contact_boots": contact_boots,
            "project_level": proj_stats,
            "superiority_ci95_gt_0": sup_ok,
            "contact_mae_guardrail_ok": contact_mae_ok,
            "contact_mae_checks": mae_checks,
            "contact_det_guardrail_ok": contact_det_ok,
            "contact_det_checks": det_checks,
            "passes_paired_gate": bool(sup_ok and contact_mae_ok and contact_det_ok),
            "projects_improved": proj_stats["projects_improved"],
        }

    if one_se_sw == 0.0:
        passed_gate = False
        promoted_sw = 0.0
        gate_reason = (
            f"Gold-only (sw=0.0, Macro-F1={per_sw_stats[0.0]['macro_f1']:.4f}) is already inside "
            f"the 1-SE band (>= {one_se_threshold:.4f}, max={max_f1:.4f} at sw={sw_max}, SE={se_max:.4f}); keep Gold-only."
        )
    else:
        ev = paired_by_sw[str(one_se_sw)]
        passed_gate = bool(ev["passes_paired_gate"])
        promoted_sw = float(one_se_sw) if passed_gate else 0.0
        if passed_gate:
            bf = ev["boot_f1"]
            gate_reason = (
                f"PASSED 1-SE + Paired Bootstrap Gate ({eval_mode}-row CV): sw={one_se_sw} is smallest weight within 1-SE of "
                f"sw_max={sw_max} ({max_f1:.4f} - {se_max:.4f} = {one_se_threshold:.4f}), strictly beats Gold-only "
                f"(delta Macro-F1={bf['delta_macro_f1']:+.4f}, 95% CI=[{bf['delta_ci95'][0]:+.4f}, {bf['delta_ci95'][1]:+.4f}], "
                f"p {bf['p_fmt']}), and passes all contact MAE (<= +{contact_mae_guardrail_m:.2f} m) & detection guardrails."
            )
        else:
            fails = []
            if not ev["superiority_ci95_gt_0"]:
                fails.append(f"95% CI of delta Macro-F1 crosses 0 ({ev['boot_f1']['delta_ci95']})")
            if not ev["contact_mae_guardrail_ok"]:
                bad_c = [k for k, ok in ev["contact_mae_checks"].items() if not ok]
                fails.append(f"Contact MAE guardrail (> +{contact_mae_guardrail_m:.2f} m upper 95% CI) failed on {bad_c}")
            if not ev["contact_det_guardrail_ok"]:
                bad_d = [k for k, ok in ev["contact_det_checks"].items() if not ok]
                fails.append(f"Contact detection guardrail failed on {bad_d}")
            gate_reason = (
                f"REJECTED by Paired Bootstrap Gate ({eval_mode}-row CV) on 1-SE candidate sw={one_se_sw}: "
                + "; ".join(fails)
                + ". Keep Gold-only."
            )

    return {
        "eval_mode": eval_mode,
        "n_eval_rows": int(len(eval_df)),
        "n_clean_rows": int(oof_df["clean_mask"].astype(bool).sum()),
        "n_holes": int(per_sw_stats[0.0]["n_holes"]),
        "n_boot": n_boot,
        "contact_mae_guardrail_m": contact_mae_guardrail_m,
        "detection_drop_guardrail": detection_drop_guardrail,
        "sw_max": float(sw_max),
        "max_macro_f1": round(float(max_f1), 5),
        "se_max": round(float(se_max), 5),
        "one_se_threshold": round(float(one_se_threshold), 5),
        "within_1se_weights": within_1se,
        "one_se_selected_sw": float(one_se_sw),
        "passed_gate": passed_gate,
        "promoted_sw": float(promoted_sw),
        "gate_reason": gate_reason,
        "per_sw_bootstrap": {str(w): per_sw_stats[w] for w in weights_sorted},
        "paired_vs_gold": paired_by_sw,
    }


def across_fold_cv_se(fold_scores: list[float] | np.ndarray) -> dict:
    """Compute classical across-K-fold cross-validation mean, SD, and SE = SD / sqrt(K) (Hastie et al., 2009)."""
    arr = np.asarray(fold_scores, dtype=np.float64)
    k = len(arr)
    if k == 0:
        raise ValueError("fold_scores must be non-empty")
    mean_v = float(arr.mean())
    sd_v = float(arr.std(ddof=1)) if k > 1 else 0.0
    se_v = float(sd_v / np.sqrt(k)) if k > 1 else 0.0
    return {
        "n_folds": int(k),
        "fold_scores": [round(float(x), 5) for x in arr],
        "mean": round(mean_v, 5),
        "sd": round(sd_v, 5),
        "se": round(se_v, 5),
    }
