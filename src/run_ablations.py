"""Consolidated Ablation Suite, Simple Baselines & Multi-Seed Verification Runner.

Consolidates all methodological ablations and baseline comparisons into a single CLI script:
  - Experiment 1 (Core 3-Way QA/QC Ablation + Simple Baselines + Multi-Seed + Project-Level Stats):
      * Raw Uncleaned vs. Naive Outlier Removal (drops VALID_COMPLEXITY + errors) vs.
        Two-Pass Leak-Free QA/QC (preserves VALID_COMPLEXITY, quarantines HUMAN_ERROR)
        across user-specified random seeds (`--seeds 42 101 ...`).
      * Pointwise Rule-Based Geochemical Cutoffs, Smoothed (<=3.0 m enclosed-run bridged) +
        Exact Monotonic Rule-Based Cutoffs (0 reversals), and Raw XGBoost (no Viterbi) vs.
        Full XGBoost + Monotonic Viterbi pipeline.
      * Reports All-Row Acc, Len-W Acc, Macro-F1 [95% CI], project-level Wilcoxon & bootstrap,
        backward stratigraphic reversals, and held-out VALID_COMPLEXITY / corestone bridging recall.
  - Experiment 2 (3-Way End-of-Hole EOH Feature Ablation):
      * Full 104 features vs. No-EOH-Geometry (100) vs. No-EOH-No-CumUp (96), stratified by
        non-BRK-terminated vs. BRK-terminated drillholes.
  - Experiment 3 (QA/QC Threshold Sensitivity Sweep):
      * Sweeps Pass-1 enclosure width (`2.0 / 3.0 / 4.0 m`), UMIA/MgO strictness (`-10% / 0% / +10%`),
        and `Core_Rec < 0.70` down-weighting (`w = 0.5` vs `1.0` on Gold+Silver).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import CUM_UP_FEATURES, EOH_GEOM_FEATURES, build_features
from metrics import (
    corestone_bridging_metrics,
    evaluate_multiclass,
    stratigraphic_reversal_stats,
)
from preprocessing import DOMAIN_ORDER_3, DOMAIN_ORDER_5, load_and_clean_assays
from silver_generalizer import generate_silver_from_teacher, load_unlabeled_logging_dedup
from source_qaqc import compute_weathering_indices, run_source_qaqc
from stat_gate import (
    format_boot_p,
    hole_bootstrap_macro_f1,
    paired_contact_bootstrap,
    paired_hole_bootstrap,
    project_level_comparison,
)
from train_gold_plus_silver import get_or_compute_fold_weights
from train_native import (
    compute_fold_nested_pass2_weights,
    detect_xgb_device,
    estimate_clean_transitions,
    fit_xgb_safe,
)
from viterbi import decode_dataset_viterbi


def _fit_fixed_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    n_classes: int,
    device: str,
    n_estimators: int = 300,
    seed: int = 42,
):
    params = dict(
        n_estimators=n_estimators,
        max_depth=7,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.75,
        min_child_weight=20,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        max_bin=256,
        device=device,
        n_jobs=-1,
        random_state=seed,
    )
    return fit_xgb_safe(params, X_tr, y_tr, w_tr, eval_set=None)


def rule_based_predict(df: pd.DataFrame, schema: str) -> np.ndarray:
    """Pointwise deterministic geochemical cutoff baseline (no ML, no smoothing, no Viterbi)."""
    work = df if "iol" in df.columns else compute_weathering_indices(df)
    mg = work["mgo"].to_numpy(dtype=np.float64)
    ni = work["ni"].to_numpy(dtype=np.float64)
    iol = work["iol"].to_numpy(dtype=np.float64)
    al = work["al2o3"].to_numpy(dtype=np.float64) if "al2o3" in work.columns else np.full(len(work), np.nan)
    depth_mid = 0.5 * (
        work["depth_from"].to_numpy(dtype=np.float64) + work["depth_to"].to_numpy(dtype=np.float64)
    )

    is_oxide = (mg < 5.0) | (np.isnan(mg) & (iol > 55.0))
    is_brk = (~is_oxide) & (mg > 35.0) & (ni < 0.50)

    if schema == "native3":
        pred = np.ones(len(work), dtype=np.int8)  # default SAP
        pred[is_oxide] = 0  # LIM
        pred[is_brk] = 2    # BRK
        return pred
    if schema == "native5":
        pred = np.full(len(work), 2, dtype=np.int8)  # default SAP
        is_ovb = is_oxide & (depth_mid <= 2.0) & ((al > 10.0) | (ni < 0.80))
        pred[is_oxide & (~is_ovb)] = 1  # LIM
        pred[is_ovb] = 0                # OVB
        is_bsap = (~is_oxide) & (~is_brk) & (ni < 1.00)
        pred[is_bsap] = 3               # BSAP
        pred[is_brk] = 4                # BRK
        return pred
    raise ValueError(f"Unknown schema: {schema}")


def smooth_and_enforce_monotonic_rule(
    hole_ids: np.ndarray,
    lengths: np.ndarray,
    raw_rule_pred: np.ndarray,
    n_classes: int,
    max_bridge_width_m: float = 3.0,
) -> np.ndarray:
    """Apply <=3.0 m enclosed-run bridging + exact global length-weighted monotonic DP per hole."""
    n = len(hole_ids)
    out = raw_rule_pred.astype(np.int8, copy=True)
    change = np.flatnonzero(hole_ids[1:] != hole_ids[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))

    for hs, he in zip(starts, ends):
        L = he - hs
        if L <= 1:
            continue
        h = out[hs:he].copy()
        hl = lengths[hs:he]

        for _ in range(4):
            changed = False
            i = 0
            while i < L:
                j = i + 1
                while j < L and h[j] == h[i]:
                    j += 1
                if i > 0 and j < L and h[i - 1] == h[j]:
                    if float(hl[i:j].sum()) <= max_bridge_width_m + 1e-9:
                        h[i:j] = h[i - 1]
                        changed = True
                i = j
            if not changed:
                break

        if np.all(h[1:] >= h[:-1]):
            out[hs:he] = h
            continue

        dp = np.full((L, n_classes), -1e18, dtype=np.float64)
        bp = np.zeros((L, n_classes), dtype=np.int8)
        s0, w0 = int(h[0]), float(hl[0])
        for k in range(n_classes):
            dp[0, k] = (w0 if k == s0 else 0.0) - 1e-6 * abs(k - s0)

        for t in range(1, L):
            st, wt = int(h[t]), float(hl[t])
            best_val, best_prev = -1e18, 0
            for k in range(n_classes):
                if dp[t - 1, k] > best_val:
                    best_val = dp[t - 1, k]
                    best_prev = k
                dp[t, k] = best_val + (wt if k == st else 0.0) - 1e-6 * abs(k - st)
                bp[t, k] = best_prev

        path = np.empty(L, dtype=np.int8)
        cur = int(np.argmax(dp[L - 1]))
        path[L - 1] = cur
        for t in range(L - 1, 0, -1):
            cur = int(bp[t, cur])
            path[t - 1] = cur
        out[hs:he] = path

    return out


def _non_brk_eoh_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    domain_order: list[str],
) -> dict:
    """Stratify accuracy, Macro-F1, and false-BRK rate by non-BRK-terminated vs. BRK-terminated holes."""
    brk_idx = domain_order.index("BRK")
    labels = list(range(len(domain_order)))
    last_y = pd.Series(y_true, index=df.index).groupby(df["hole_id"], sort=False).transform("last").to_numpy()
    non_brk_mask = last_y != brk_idx
    brk_mask = ~non_brk_mask

    is_eoh_row = np.zeros(len(df), dtype=bool)
    hids = df["hole_id"].to_numpy()
    is_eoh_row[:-1] = hids[:-1] != hids[1:]
    is_eoh_row[-1] = True

    def _calc(m: np.ndarray) -> dict:
        if not m.any():
            return {"n_rows": 0, "n_holes": 0, "accuracy_pct": None, "macro_f1": None, "false_brk_rate_pct": None, "eoh_row_false_brk_pct": None}
        yt, yp = y_true[m], y_pred[m]
        non_brk_eoh = m & is_eoh_row & (y_true != brk_idx)
        return {
            "n_rows": int(m.sum()),
            "n_holes": int(df.loc[m, "hole_id"].nunique()),
            "accuracy_pct": round(float(accuracy_score(yt, yp) * 100.0), 2),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", labels=labels, zero_division=0)), 4),
            "false_brk_rate_pct": round(float(np.mean(yp[yt != brk_idx] == brk_idx) * 100.0), 2) if (yt != brk_idx).any() else 0.0,
            "eoh_row_false_brk_pct": round(float(np.mean(y_pred[non_brk_eoh] == brk_idx) * 100.0), 2) if non_brk_eoh.any() else None,
        }

    return {
        "non_brk_terminated_holes": _calc(non_brk_mask),
        "brk_terminated_holes": _calc(brk_mask),
    }


def _summarize_seeds(vals: list[float], digits: int = 5) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), digits),
        "sd": round(float(arr.std(ddof=1)), digits) if len(arr) > 1 else 0.0,
        "min": round(float(arr.min()), digits),
        "max": round(float(arr.max()), digits),
    }


def _run_cv_arm(
    X_np: np.ndarray,
    y: np.ndarray,
    hole_ids: np.ndarray,
    depth_to: np.ndarray,
    lengths: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    w_tr_by_fold: list[np.ndarray],
    domain_order: list[str],
    device: str,
    n_estimators: int = 300,
    seed: int = 42,
    trans_w: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run leak-free LPO-CV for one ablation arm and return (oof_raw, oof_vit, all_row_metrics)."""
    n_classes = len(domain_order)
    oof_raw = np.empty(len(y), dtype=np.int8)
    oof_vit = np.empty(len(y), dtype=np.int8)

    for f_idx, (tr_idx, va_idx) in enumerate(folds):
        w_f = w_tr_by_fold[f_idx]
        keep_rel = w_f > 0.0
        tr_keep = tr_idx[keep_rel]
        clf = _fit_fixed_xgb(
            X_np[tr_keep], y[tr_keep], w_f[keep_rel],
            n_classes=n_classes, device=device, n_estimators=n_estimators, seed=seed + f_idx + 1,
        )
        vp = clf.predict_proba(X_np[va_idx]).astype(np.float32)
        oof_raw[va_idx] = np.argmax(vp, axis=1).astype(np.int8)
        li, lt = estimate_clean_transitions(hole_ids[tr_idx], y[tr_idx], w_f, n_classes=n_classes)
        oof_vit[va_idx] = decode_dataset_viterbi(hole_ids[va_idx], vp, li, lt, trans_weight=trans_w, init_weight=1.0)
        del clf, vp
        gc.collect()

    metrics = evaluate_multiclass(hole_ids, depth_to, y, oof_vit, domain_order, eval_mask=None, lengths=lengths)
    return oof_raw, oof_vit, metrics


def run_exp1_qaqc_and_baselines(
    schema: str,
    df_gold: pd.DataFrame,
    X_gold_np: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    w_twopass_by_fold: list[np.ndarray],
    device: str,
    seeds: list[int],
    n_estimators: int = 300,
    n_boot: int = 1000,
) -> dict:
    """Experiment 1: 3-Way QA/QC Ablation (multi-seed) + Pointwise & Smoothed Monotonic Baselines."""
    t0 = time.time()
    domain_order = DOMAIN_ORDER_3 if schema == "native3" else DOMAIN_ORDER_5
    domain_col = "domain_3" if schema == "native3" else "domain_5"
    n_classes = len(domain_order)

    print(f"\n{'='*82}")
    print(f"[EXP 1] 3-Way QA/QC Ablation & Simple Baselines ({schema.upper()}, seeds={seeds})")
    print(f"{'='*82}")

    y = df_gold["target"].to_numpy(dtype=np.int8)
    hole_ids = df_gold["hole_id"].to_numpy()
    depth_to = df_gold["depth_to"].to_numpy(dtype=np.float64)
    lengths = np.maximum((df_gold["depth_to"] - df_gold["depth_from"]).to_numpy(dtype=np.float64), 0.0)
    groups = df_gold["project_prefix"].to_numpy()

    q_p1 = run_source_qaqc(df_gold, domain_col=domain_col, domain_order=domain_order, low_rec_weight=0.5)
    tier_p1 = q_p1["qaqc_tier"].to_numpy()

    arms = {
        "raw_uncleaned": [np.ones(len(tr), dtype=np.float32) for tr, _ in folds],
        "naive_outlier_removal": [(tier_p1[tr] == "CLEAN").astype(np.float32) for tr, _ in folds],
        "twopass_qaqc": w_twopass_by_fold,
    }

    per_seed = {arm: [] for arm in arms}
    first_seed_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for s_idx, seed in enumerate(seeds):
        for arm_name, w_list in arms.items():
            oof_raw, oof_vit, m = _run_cv_arm(
                X_gold_np, y, hole_ids, depth_to, lengths, folds, w_list, domain_order,
                device=device, n_estimators=n_estimators, seed=seed,
            )
            cb = corestone_bridging_metrics(q_p1, y, oof_raw, oof_vit)
            per_seed[arm_name].append({
                "seed": seed,
                "accuracy": round(m["accuracy"], 5),
                "len_weighted_acc": round(m["len_weighted_acc"], 5),
                "macro_f1": round(m["macro_f1"], 5),
                "all_vc_raw_recall_pct": cb["all_valid_complexity"]["raw_recall_pct"],
                "all_vc_vit_recall_pct": cb["all_valid_complexity"]["viterbi_recall_pct"],
                "corestone_raw_recall_pct": cb["sap_fresh_peridotite_corestones"]["raw_recall_pct"],
                "corestone_vit_recall_pct": cb["sap_fresh_peridotite_corestones"]["viterbi_recall_pct"],
            })
            if s_idx == 0:
                first_seed_preds[arm_name] = (oof_raw, oof_vit)
                print(
                    f"  [Seed {seed} | {arm_name:22s}] Acc={m['accuracy']:.4f} | MacF1={m['macro_f1']:.4f} | "
                    f"AllVC(raw/vit)={cb['all_valid_complexity']['raw_recall_pct']}%/{cb['all_valid_complexity']['viterbi_recall_pct']}% | "
                    f"Corestone(raw/vit)={cb['sap_fresh_peridotite_corestones']['raw_recall_pct']}%/{cb['sap_fresh_peridotite_corestones']['viterbi_recall_pct']}%"
                )

    seed_summary = {}
    for arm_name, recs in per_seed.items():
        seed_summary[arm_name] = {
            "accuracy": _summarize_seeds([r["accuracy"] for r in recs]),
            "macro_f1": _summarize_seeds([r["macro_f1"] for r in recs]),
            "all_vc_vit_recall_pct": _summarize_seeds([r["all_vc_vit_recall_pct"] for r in recs if r["all_vc_vit_recall_pct"] is not None], digits=2) if any(r["all_vc_vit_recall_pct"] is not None for r in recs) else None,
        }

    # Paired bootstrap & project-level stats on primary seed
    paired_qaqc = {}
    for base_arm in ["raw_uncleaned", "naive_outlier_removal"]:
        pb = paired_hole_bootstrap(
            hole_ids, y, first_seed_preds[base_arm][1], first_seed_preds["twopass_qaqc"][1],
            n_classes=n_classes, n_boot=n_boot, seed=42, lengths=lengths, domain_order=domain_order,
        )
        pb["p_fmt"] = format_boot_p(pb["p_value"], n_boot)
        cb_p = paired_contact_bootstrap(
            hole_ids, depth_to, y, first_seed_preds[base_arm][1], first_seed_preds["twopass_qaqc"][1],
            domain_order=domain_order, n_boot=n_boot, seed=42,
        )
        proj_p = project_level_comparison(
            groups, y, first_seed_preds[base_arm][1], first_seed_preds["twopass_qaqc"][1],
            n_classes=n_classes, n_boot=n_boot, seed=42, min_rows=50,
        )
        paired_qaqc[f"twopass_vs_{base_arm}"] = {
            "hole_bootstrap": pb,
            "contact_boots": cb_p,
            "project_level": proj_p,
        }

    # Simple Baselines comparison: Pointwise Rule, Smoothed+Monotonic Rule, Raw XGB, Full XGB+Viterbi
    pred_rule = rule_based_predict(df_gold, schema)
    pred_sm_rule = smooth_and_enforce_monotonic_rule(hole_ids, lengths, pred_rule, n_classes=n_classes, max_bridge_width_m=3.0)
    pred_raw_xgb, pred_full_vit = first_seed_preds["twopass_qaqc"]

    is_vc = (q_p1["qaqc_tier"] == "VALID_COMPLEXITY").to_numpy()
    is_cs = q_p1["qaqc_reason"].str.contains("SAP_FRESH_PERIDOTITE_CHEM", na=False).to_numpy() & is_vc

    baselines = {}
    for bname, yp in [
        ("rule_based_pointwise", pred_rule),
        ("rule_based_smoothed_monotonic", pred_sm_rule),
        ("raw_xgboost_no_viterbi", pred_raw_xgb),
        ("full_xgb_plus_viterbi", pred_full_vit),
    ]:
        boot = hole_bootstrap_macro_f1(hole_ids, y, yp, n_classes=n_classes, n_boot=n_boot, seed=42, lengths=lengths)
        rev = stratigraphic_reversal_stats(hole_ids, yp)
        baselines[bname] = {
            "accuracy": round(boot["accuracy"], 5),
            "len_weighted_acc": round(boot["len_weighted_acc"], 5),
            "macro_f1": round(boot["macro_f1"], 5),
            "macro_f1_ci95": [round(x, 5) for x in boot["macro_f1_ci95"]],
            "stratigraphic_validity": rev,
            "valid_complexity_recall_pct": round(float(np.mean(yp[is_vc] == y[is_vc]) * 100.0), 2) if is_vc.any() else None,
            "fresh_corestone_recall_pct": round(float(np.mean(yp[is_cs] == y[is_cs]) * 100.0), 2) if is_cs.any() else None,
        }
        print(
            f"  [Baseline {bname:30s}] Acc={boot['accuracy']*100:5.2f}% MacF1={boot['macro_f1']:.4f} | "
            f"Valid={rev['stratigraphic_validity_pct']:6.2f}% (rev={rev['total_backward_transitions']:,}) | "
            f"VC_Rec={baselines[bname]['valid_complexity_recall_pct']}%"
        )

    paired_baselines = {}
    for bname, yp in [
        ("rule_based_pointwise", pred_rule),
        ("rule_based_smoothed_monotonic", pred_sm_rule),
        ("raw_xgboost_no_viterbi", pred_raw_xgb),
    ]:
        pb = paired_hole_bootstrap(hole_ids, y, yp, pred_full_vit, n_classes=n_classes, n_boot=n_boot, seed=42, lengths=lengths)
        paired_baselines[f"full_vs_{bname}"] = {
            "delta_macro_f1": round(pb["delta_macro_f1"], 5),
            "delta_ci95": [round(x, 5) for x in pb["delta_ci95"]],
            "p_value": pb["p_value"],
            "p_fmt": format_boot_p(pb["p_value"], n_boot),
        }

    return {
        "schema": schema,
        "seeds": seeds,
        "qaqc_3way_per_seed": per_seed,
        "qaqc_3way_summary": seed_summary,
        "qaqc_paired_primary_seed": paired_qaqc,
        "simple_baselines": baselines,
        "simple_baselines_paired": paired_baselines,
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_exp2_eoh_ablation(
    schema: str,
    df_gold: pd.DataFrame,
    X_gold_df: pd.DataFrame,
    feature_names: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    w_twopass_by_fold: list[np.ndarray],
    device: str,
    n_estimators: int = 300,
    n_boot: int = 1000,
) -> dict:
    """Experiment 2: 3-Way EOH Feature Ablation (Full 104 vs No-EOH-Geom 100 vs No-EOH-No-CumUp 96)."""
    t0 = time.time()
    domain_order = DOMAIN_ORDER_3 if schema == "native3" else DOMAIN_ORDER_5
    n_classes = len(domain_order)

    print(f"\n{'='*82}")
    print(f"[EXP 2] 3-Way EOH Feature Ablation ({schema.upper()})")
    print(f"{'='*82}")

    y = df_gold["target"].to_numpy(dtype=np.int8)
    hole_ids = df_gold["hole_id"].to_numpy()
    depth_to = df_gold["depth_to"].to_numpy(dtype=np.float64)
    lengths = np.maximum((df_gold["depth_to"] - df_gold["depth_from"]).to_numpy(dtype=np.float64), 0.0)

    feat_sets = {
        "full_104": feature_names,
        "no_eoh_geom_100": [c for c in feature_names if c not in EOH_GEOM_FEATURES],
        "no_eoh_no_cumup_96": [c for c in feature_names if c not in EOH_GEOM_FEATURES and c not in CUM_UP_FEATURES],
    }

    cv_preds: dict[str, np.ndarray] = {}
    cv_res: dict[str, dict] = {}
    for arm_name, cols in feat_sets.items():
        X_sub = X_gold_df[cols].to_numpy(dtype=np.float32)
        _, oof_vit, m = _run_cv_arm(
            X_sub, y, hole_ids, depth_to, lengths, folds, w_twopass_by_fold,
            domain_order, device=device, n_estimators=n_estimators, seed=42,
        )
        cv_preds[arm_name] = oof_vit
        boot = hole_bootstrap_macro_f1(hole_ids, y, oof_vit, n_classes=n_classes, n_boot=n_boot, seed=42)
        eoh_strat = _non_brk_eoh_metrics(df_gold, y, oof_vit, domain_order)
        cv_res[arm_name] = {
            "n_features": len(cols),
            "accuracy": round(m["accuracy"], 5),
            "macro_f1": round(m["macro_f1"], 5),
            "macro_f1_ci95": [round(x, 5) for x in boot["macro_f1_ci95"]],
            "eoh_stratified": eoh_strat,
        }
        nb = eoh_strat["non_brk_terminated_holes"]
        print(
            f"  [{arm_name:20s}] ({len(cols):3d} feats) | All MacF1={m['macro_f1']:.4f} | "
            f"Non-BRK holes ({nb['n_holes']:,}): Acc={nb['accuracy_pct']}% FalseBRK={nb['false_brk_rate_pct']}%"
        )

    paired = {}
    for arm_name in ["no_eoh_geom_100", "no_eoh_no_cumup_96"]:
        pb = paired_hole_bootstrap(hole_ids, y, cv_preds["full_104"], cv_preds[arm_name], n_classes=n_classes, n_boot=n_boot, seed=42)
        pb["p_fmt"] = format_boot_p(pb["p_value"], n_boot)
        paired[f"{arm_name}_vs_full_104"] = pb

    return {
        "schema": schema,
        "cv": cv_res,
        "cv_paired_vs_full_104": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_exp3_qaqc_sensitivity(
    df_n3: pd.DataFrame,
    X_n3_np: np.ndarray,
    folds_n3: list[tuple[np.ndarray, np.ndarray]],
    w_n3_base_by_fold: list[np.ndarray],
    df_u: pd.DataFrame | None,
    X_u_np: np.ndarray | None,
    device: str,
    n_estimators: int = 300,
    inner_n_estimators: int = 220,
) -> dict:
    """Experiment 3: QA/QC Threshold Sensitivity Sweep (Enclosure 2/3/4m, UMIA/MgO +/-10%, Core_Rec w=0.5 vs 1.0)."""
    t0 = time.time()
    print(f"\n{'='*82}")
    print("[EXP 3] QA/QC Parameter Sensitivity Sweep (2/3/4m, +/-10% Cutoffs, Core_Rec w=0.5 vs 1.0)")
    print(f"{'='*82}")

    y = df_n3["target"].to_numpy(dtype=np.int8)
    hole_ids = df_n3["hole_id"].to_numpy()
    depth_to = df_n3["depth_to"].to_numpy(dtype=np.float64)
    lengths = np.maximum((df_n3["depth_to"] - df_n3["depth_from"]).to_numpy(dtype=np.float64), 0.0)
    groups = df_n3["project_prefix"].to_numpy()

    configs = [
        ("baseline_3m_0pct", 3.0, 0.0),
        ("enclosure_2m", 2.0, 0.0),
        ("enclosure_4m", 4.0, 0.0),
        ("cutoffs_minus10pct_looser", 3.0, -0.10),
        ("cutoffs_plus10pct_stricter", 3.0, +0.10),
    ]
    sweep_res = {}
    for cname, max_thk, shift in configs:
        q_diag = run_source_qaqc(df_n3, "domain_3", DOMAIN_ORDER_3, max_corestone_thickness_m=max_thk, strictness_shift=shift)
        p1_tiers = q_diag["qaqc_tier"].value_counts().to_dict()

        if cname == "baseline_3m_0pct":
            w_by_fold = w_n3_base_by_fold
        else:
            w_by_fold = []
            for f_idx, (tr_idx, _) in enumerate(folds_n3):
                df_tr = df_n3.iloc[tr_idx].reset_index(drop=True)
                wf, _ = compute_fold_nested_pass2_weights(
                    df_tr=df_tr, X_tr_np=X_n3_np[tr_idx], y_tr=y[tr_idx], groups_tr=groups[tr_idx],
                    domain_col="domain_3", domain_order=DOMAIN_ORDER_3, device=device,
                    max_corestone_thickness_m=max_thk, strictness_shift=shift,
                    inner_n_estimators=min(inner_n_estimators, n_estimators), seed=100 + f_idx * 10,
                )
                w_by_fold.append(wf)

        _, _, m = _run_cv_arm(
            X_n3_np, y, hole_ids, depth_to, lengths, folds_n3, w_by_fold, DOMAIN_ORDER_3,
            device=device, n_estimators=n_estimators, seed=42,
        )
        sweep_res[cname] = {
            "max_corestone_thickness_m": max_thk,
            "strictness_shift": shift,
            "p1_tiers": p1_tiers,
            "accuracy": round(m["accuracy"], 5),
            "macro_f1": round(m["macro_f1"], 5),
            "contacts": {k: round(v["mae_m"], 4) for k, v in m["contacts"].items()},
        }
        print(f"  [{cname:28s}] P1_VC={p1_tiers.get('VALID_COMPLEXITY',0):4d} P1_ERR={p1_tiers.get('HUMAN_ERROR',0):4d} | MacF1={m['macro_f1']:.4f}")

    core_rec_res = {}
    if df_u is not None and X_u_np is not None:
        sw_test = 0.2
        for lrw in [0.5, 1.0]:
            oof_vit = np.empty(len(df_n3), dtype=np.int8)
            for f_idx, (tr_idx, va_idx) in enumerate(folds_n3):
                w_f = w_n3_base_by_fold[f_idx]
                tr_keep = tr_idx[w_f > 0.0]
                li_f, lt_f = estimate_clean_transitions(hole_ids[tr_idx], y[tr_idx], w_f, n_classes=3)
                teacher_f = _fit_fixed_xgb(X_n3_np[tr_keep], y[tr_keep], w_f[w_f > 0.0], 3, device, n_estimators, seed=42 + f_idx + 1)
                p_u_f = teacher_f.predict_proba(X_u_np).astype(np.float32)
                del teacher_f
                y_sil_f, w_sil_f, _, _ = generate_silver_from_teacher(
                    df_u, p_u_f, li_f, lt_f, schema="native3", max_cst_enclosed_m=3.0, low_rec_weight=lrw
                )
                sk = w_sil_f > 0.0
                X_c = np.vstack([X_n3_np[tr_keep], X_u_np[sk]])
                y_c = np.concatenate([y[tr_keep], y_sil_f[sk]])
                w_c = np.concatenate([w_f[w_f > 0.0], w_sil_f[sk] * np.float32(sw_test)])
                clf = _fit_fixed_xgb(X_c, y_c, w_c, 3, device, n_estimators, seed=42 + f_idx + 1)
                vp = clf.predict_proba(X_n3_np[va_idx]).astype(np.float32)
                oof_vit[va_idx] = decode_dataset_viterbi(hole_ids[va_idx], vp, li_f, lt_f, trans_weight=0.25, init_weight=1.0)
                del clf, vp, X_c, y_c, w_c, p_u_f, y_sil_f, w_sil_f
                gc.collect()

            m = evaluate_multiclass(hole_ids, depth_to, y, oof_vit, DOMAIN_ORDER_3, lengths=lengths)
            core_rec_res[f"low_rec_w_{lrw}"] = {
                "silver_weight": sw_test,
                "low_rec_weight": lrw,
                "accuracy": round(m["accuracy"], 5),
                "macro_f1": round(m["macro_f1"], 5),
                "contacts": {k: round(v["mae_m"], 4) for k, v in m["contacts"].items()},
            }
            print(f"  [Gold+Silver N3 sw={sw_test} low_rec_w={lrw}] Acc={m['accuracy']:.4f} | MacF1={m['macro_f1']:.4f}")

    return {
        "gold_n3_threshold_sweep": sweep_res,
        "core_rec_weight_sweep": core_rec_res,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run consolidated Exp 1 (QA/QC + baselines + seeds), Exp 2 (EOH), and Exp 3 (Sensitivity).")
    parser.add_argument("--gold-n3-csv", default=str(ROOT_DIR / "data" / "synthetic" / "gold_n3.csv"))
    parser.add_argument("--gold-n5-csv", default=str(ROOT_DIR / "data" / "synthetic" / "gold_n5.csv"))
    parser.add_argument("--unlabeled-csv", default=str(ROOT_DIR / "data" / "synthetic" / "portfolio_u.csv"))
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "outputs" / "synthetic"))
    parser.add_argument("--exps", nargs="+", choices=["exp1", "exp2", "exp3"], default=["exp1", "exp2", "exp3"])
    parser.add_argument("--schemas", nargs="+", choices=["native3", "native5"], default=["native3", "native5"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101])
    parser.add_argument("--n-est", type=int, default=120, help="Outer boosting rounds (fast demo default 120; study uses 300).")
    parser.add_argument("--inner-n-est", type=int, default=220, help="Inner Pass-2 OOF boosting rounds (capped at --n-est; study uses 220).")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = detect_xgb_device() if args.device == "auto" else args.device
    print(f"Running Ablations | device={device.upper()} | exps={args.exps} | schemas={args.schemas} | seeds={args.seeds}")

    schema_data = {}
    for schema, csv_p, dord, dcol in [
        ("native3", Path(args.gold_n3_csv), DOMAIN_ORDER_3, "domain_3"),
        ("native5", Path(args.gold_n5_csv), DOMAIN_ORDER_5, "domain_5"),
    ]:
        if schema not in args.schemas and not ("exp3" in args.exps and schema == "native3"):
            continue
        df_g = load_and_clean_assays(str(csv_p), require_target=True, schema=schema)
        X_g, feat_names = build_features(df_g)
        X_g_np = X_g[feat_names].to_numpy(dtype=np.float32)
        y_g = df_g["target"].to_numpy(dtype=np.int8)
        groups_g = df_g["project_prefix"].to_numpy()
        gkf = GroupKFold(n_splits=min(5, int(df_g["project_prefix"].nunique())))
        folds = list(gkf.split(X_g_np, y_g, groups=groups_g))

        cache_p = out_dir / f"fold_nested_weights_{schema}.npz"
        w_twopass = get_or_compute_fold_weights(
            df_g, X_g_np, y_g, groups_g, folds,
            schema=schema, domain_col=dcol, domain_order=dord,
            device=device, cache_path=cache_p, low_rec_weight=0.5,
            inner_n_estimators=min(args.inner_n_est, args.n_est),
        )
        schema_data[schema] = (df_g, X_g, X_g_np, feat_names, folds, w_twopass)

    all_res: dict = {}
    if "exp1" in args.exps:
        all_res["exp1_qaqc_and_baselines"] = {}
        for schema in args.schemas:
            df_g, _, X_g_np, _, folds, w_twopass = schema_data[schema]
            all_res["exp1_qaqc_and_baselines"][schema] = run_exp1_qaqc_and_baselines(
                schema, df_g, X_g_np, folds, w_twopass,
                device=device, seeds=args.seeds, n_estimators=args.n_est, n_boot=args.n_boot,
            )

    if "exp2" in args.exps:
        all_res["exp2_eoh_ablation"] = {}
        for schema in args.schemas:
            df_g, X_g, _, fnames, folds, w_twopass = schema_data[schema]
            all_res["exp2_eoh_ablation"][schema] = run_exp2_eoh_ablation(
                schema, df_g, X_g, fnames, folds, w_twopass,
                device=device, n_estimators=args.n_est, n_boot=args.n_boot,
            )

    if "exp3" in args.exps:
        df_n3, _, X_n3_np, fnames, folds_n3, w_twopass_n3 = schema_data["native3"]
        df_u, X_u_np = None, None
        if args.unlabeled_csv and Path(args.unlabeled_csv).exists():
            df_u = load_unlabeled_logging_dedup(args.unlabeled_csv)
            X_u, _ = build_features(df_u)
            X_u_np = X_u[fnames].to_numpy(dtype=np.float32)
        all_res["exp3_qaqc_sensitivity"] = run_exp3_qaqc_sensitivity(
            df_n3, X_n3_np, folds_n3, w_twopass_n3, df_u, X_u_np,
            device=device, n_estimators=args.n_est,
            inner_n_estimators=min(args.inner_n_est, args.n_est),
        )

    out_json = out_dir / "ablations_report.json"
    all_res["total_runtime_s"] = round(time.time() - t_all, 1)
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved consolidated ablations report -> {out_json} ({time.time()-t_all:.1f}s total)")


if __name__ == "__main__":
    main()
