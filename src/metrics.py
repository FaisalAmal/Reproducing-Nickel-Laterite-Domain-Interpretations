"""Geological & ML evaluation metrics: interval, length-weighted, contacts, bridging recall, and metal reconciliation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def stratigraphic_reversal_stats(hole_ids: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute backward stratigraphic transition counts, affected holes, and % valid holes."""
    n = len(hole_ids)
    same_hole = np.zeros(n, dtype=bool)
    same_hole[1:] = hole_ids[1:] == hole_ids[:-1]
    backward = same_hole & (y_pred < np.roll(y_pred, 1))
    n_holes = int((~same_hole).sum())
    bad_holes = int(pd.Series(hole_ids[backward]).nunique()) if backward.any() else 0
    return {
        "n_holes": n_holes,
        "holes_with_ge1_reversal": bad_holes,
        "total_backward_transitions": int(backward.sum()),
        "stratigraphic_validity_pct": round(float((1.0 - bad_holes / max(n_holes, 1)) * 100.0), 3),
    }


def evaluate_multiclass(
    hole_ids: np.ndarray,
    depth_to: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    domain_order: list[str],
    eval_mask: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
) -> dict:
    """Compute interval accuracy, length-weighted accuracy, Macro-F1, contact MAE, and stratigraphic validity."""
    n_cls = len(domain_order)
    labels = list(range(n_cls))

    if eval_mask is not None:
        yt = y_true[eval_mask]
        yp = y_pred[eval_mask]
        h_eval = hole_ids[eval_mask]
        d_eval = depth_to[eval_mask]
        l_eval = lengths[eval_mask] if lengths is not None else None
    else:
        yt = y_true
        yp = y_pred
        h_eval = hole_ids
        d_eval = depth_to
        l_eval = lengths

    acc = float(accuracy_score(yt, yp))
    len_w_acc = (
        float(np.sum(l_eval * (yt == yp)) / max(float(np.sum(l_eval)), 1e-12))
        if l_eval is not None
        else acc
    )
    macro_f1 = float(f1_score(yt, yp, average="macro", labels=labels, zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, average="weighted", labels=labels, zero_division=0))
    per_f1 = f1_score(yt, yp, average=None, labels=labels, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)

    rev = stratigraphic_reversal_stats(hole_ids, y_pred)

    tmp = pd.DataFrame({
        "hole_id": h_eval,
        "depth_to": d_eval,
        "y_true": yt,
        "y_pred": yp,
    })
    contacts = {}
    for i in range(n_cls - 1):
        name = f"{domain_order[i]}_{domain_order[i+1]}_contact"
        tu = tmp.loc[tmp["y_true"] == i].groupby("hole_id")["depth_to"].max()
        tl = tmp.loc[tmp["y_true"] == i + 1, "hole_id"].unique()
        tc = tu.loc[tu.index.isin(tl)]

        pu = tmp.loc[tmp["y_pred"] == i].groupby("hole_id")["depth_to"].max()
        pl = tmp.loc[tmp["y_pred"] == i + 1, "hole_id"].unique()
        pc = pu.loc[pu.index.isin(pl)]

        common = tc.index.intersection(pc.index)
        abs_err = np.abs(tc.loc[common] - pc.loc[common]).to_numpy()
        contacts[name] = {
            "n_true": int(len(tc)),
            "n_matched": int(len(common)),
            "detection_rate": float(len(common) / max(len(tc), 1)),
            "mae_m": float(np.mean(abs_err)) if len(abs_err) else float("nan"),
            "median_ae_m": float(np.median(abs_err)) if len(abs_err) else float("nan"),
            "within_1m_pct": float(np.mean(abs_err <= 1.001) * 100.0) if len(abs_err) else float("nan"),
            "within_2m_pct": float(np.mean(abs_err <= 2.001) * 100.0) if len(abs_err) else float("nan"),
        }

    return {
        "accuracy": acc,
        "len_weighted_acc": len_w_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_f1": {domain_order[i]: float(per_f1[i]) for i in range(n_cls)},
        "n_holes": rev["n_holes"],
        "holes_with_reversals": rev["holes_with_ge1_reversal"],
        "total_backward_transitions": rev["total_backward_transitions"],
        "stratigraphic_validity_pct": rev["stratigraphic_validity_pct"],
        "confusion_matrix": cm.tolist(),
        "contacts": contacts,
        "report": classification_report(yt, yp, labels=labels, target_names=domain_order, digits=4, zero_division=0),
    }


def corestone_bridging_metrics(
    qaqc_p1_df: pd.DataFrame,
    y_true: np.ndarray,
    pred_raw: np.ndarray,
    pred_vit: np.ndarray,
) -> dict:
    """Compute held-out bridging recall on Pass-1 VALID_COMPLEXITY intervals (all & fresh peridotite corestones)."""
    is_vc = (qaqc_p1_df["qaqc_tier"] == "VALID_COMPLEXITY").to_numpy()
    is_corestone = qaqc_p1_df["qaqc_reason"].str.contains("SAP_FRESH_PERIDOTITE_CHEM", na=False).to_numpy() & is_vc
    is_fepocket = qaqc_p1_df["qaqc_reason"].str.contains("SAP_STRONG_LIMONITE_CHEM", na=False).to_numpy() & is_vc

    def _sub(m: np.ndarray) -> dict:
        n_m = int(m.sum())
        if n_m == 0:
            return {"n": 0, "raw_recall_pct": None, "viterbi_recall_pct": None}
        return {
            "n": n_m,
            "raw_recall_pct": round(float(np.mean(pred_raw[m] == y_true[m]) * 100.0), 2),
            "viterbi_recall_pct": round(float(np.mean(pred_vit[m] == y_true[m]) * 100.0), 2),
        }

    return {
        "all_valid_complexity": _sub(is_vc),
        "sap_fresh_peridotite_corestones": _sub(is_corestone),
        "sap_strong_limonite_pockets": _sub(is_fepocket),
    }


def meterage_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lengths: np.ndarray,
    domain_order: list[str],
) -> dict:
    """Compute meterage-weighted confusion matrix (meters & % of manual domain meters)."""
    k = len(domain_order)
    mat_m = np.zeros((k, k), dtype=np.float64)
    np.add.at(mat_m, (y_true, y_pred), lengths)

    row_sums = mat_m.sum(axis=1)
    col_sums = mat_m.sum(axis=0)
    tot_m = float(mat_m.sum())
    pct_of_manual = np.divide(
        mat_m * 100.0,
        row_sums[:, None],
        out=np.zeros_like(mat_m),
        where=row_sums[:, None] > 0.0,
    )

    by_dom = {}
    for i, rname in enumerate(domain_order):
        by_dom[rname] = {
            "manual_total_m": round(float(row_sums[i]), 1),
            "meters": {domain_order[j]: round(float(mat_m[i, j]), 1) for j in range(k)},
            "pct_of_manual": {domain_order[j]: round(float(pct_of_manual[i, j]), 2) for j in range(k)},
        }

    return {
        "domain_order": domain_order,
        "total_meters": round(tot_m, 1),
        "len_weighted_accuracy_pct": round(float(np.trace(mat_m) / max(tot_m, 1e-12) * 100.0), 2),
        "manual_totals_m": {domain_order[i]: round(float(row_sums[i]), 1) for i in range(k)},
        "predicted_totals_m": {domain_order[j]: round(float(col_sums[j]), 1) for j in range(k)},
        "by_manual_domain": by_dom,
    }


def compute_metal_reconciliation(
    df: pd.DataFrame,
    lengths: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    domain_order: list[str],
) -> dict:
    """Compute meterage, length-weighted grade, and relative contained-Ni (sum(L * Ni%)) per domain."""
    ni = df["ni"].to_numpy(dtype=np.float64)
    fe = df["fe2o3"].to_numpy(dtype=np.float64)
    mg = df["mgo"].to_numpy(dtype=np.float64)
    tot_m = float(lengths.sum())
    valid_ni = np.isfinite(ni)
    tot_metal_all = float(np.sum(lengths[valid_ni] * ni[valid_ni]))

    def _agg(labels_arr: np.ndarray, cls_idx: int) -> dict:
        m = labels_arr == cls_idx
        meters = float(lengths[m].sum())
        m_ni = m & np.isfinite(ni)
        m_fe = m & np.isfinite(fe)
        m_mg = m & np.isfinite(mg)
        rel_ni = float(np.sum(lengths[m_ni] * ni[m_ni])) if m_ni.any() else 0.0
        mean_ni = float(rel_ni / max(float(lengths[m_ni].sum()), 1e-12)) if m_ni.any() else float("nan")
        mean_fe = float(np.sum(lengths[m_fe] * fe[m_fe]) / max(float(lengths[m_fe].sum()), 1e-12)) if m_fe.any() else float("nan")
        mean_mg = float(np.sum(lengths[m_mg] * mg[m_mg]) / max(float(lengths[m_mg].sum()), 1e-12)) if m_mg.any() else float("nan")
        return {
            "n_intervals": int(m.sum()),
            "meters": round(meters, 1),
            "pct_meters": round(float(meters / max(tot_m, 1e-12) * 100.0), 2),
            "mean_ni_pct": None if np.isnan(mean_ni) else round(mean_ni, 4),
            "mean_fe2o3_pct": None if np.isnan(mean_fe) else round(mean_fe, 2),
            "mean_mgo_pct": None if np.isnan(mean_mg) else round(mean_mg, 2),
            "rel_contained_ni_m_pct": round(rel_ni, 1),
            "pct_total_contained_ni": round(float(rel_ni / max(tot_metal_all, 1e-12) * 100.0), 2),
        }

    rows = {}
    for idx, dname in enumerate(domain_order):
        man = _agg(y_true, idx)
        mod = _agg(y_pred, idx)
        dm_pct = round(float((mod["meters"] - man["meters"]) / max(man["meters"], 1e-9) * 100.0), 2) if man["meters"] > 0 else None
        dni_pct = round(float((mod["rel_contained_ni_m_pct"] - man["rel_contained_ni_m_pct"]) / max(man["rel_contained_ni_m_pct"], 1e-9) * 100.0), 2) if man["rel_contained_ni_m_pct"] > 0 else None
        rows[dname] = {
            "manual": man,
            "model": mod,
            "delta_meters": round(mod["meters"] - man["meters"], 1),
            "delta_meters_rel_pct": dm_pct,
            "delta_ni_pct_abs": None if (man["mean_ni_pct"] is None or mod["mean_ni_pct"] is None) else round(mod["mean_ni_pct"] - man["mean_ni_pct"], 4),
            "delta_contained_ni_m_pct": round(mod["rel_contained_ni_m_pct"] - man["rel_contained_ni_m_pct"], 1),
            "delta_contained_ni_rel_pct": dni_pct,
        }

    return {
        "total_meters": round(tot_m, 1),
        "total_rel_contained_ni_m_pct": round(tot_metal_all, 1),
        "by_domain": rows,
    }
